"""Reference ingestion pipeline for the Kantor corpus (Phase 2 — future re-index).

This rebuilds the Pinecone index from source documents with better chunking and
richer metadata than the current index. It is intentionally decoupled from the app
and shares the embedding model name via ``kantor.config.EMBED_MODEL`` so the two can
never drift.

It is NOT wired into the Streamlit app and is not required to run it. Run it manually
when you want to re-index, e.g. after upgrading the encoder.

Usage:
    pip install -r ingest/requirements-ingest.txt
    export PINECONE_API_KEY=...
    python -m ingest.ingest --source ./corpus --recreate

Notes on encoder choice (see kantor/config.py):
  * all-MiniLM-L6-v2   — 384-dim, what the live index uses today.
  * bge-small-en-v1.5  — 384-dim, drop-in dimension-compatible upgrade over MiniLM.
  * bge-base-en-v1.5   — 768-dim, stronger but requires recreating the index
                         (dimension is immutable) and the query-side instruction
                         prefix in kantor/config.QUERY_INSTRUCTION.
Switching encoders: update EMBED_MODEL (and QUERY_INSTRUCTION) in kantor/config.py,
then re-run this with --recreate so the app and index stay in sync.
"""

import argparse
import os
import re
import sys

# Allow `python ingest/ingest.py` as well as `python -m ingest.ingest`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kantor import config  # noqa: E402
from kantor.catalog import clean_title, parse_year  # noqa: E402

# Chunking parameters. Sentence-aware chunks with overlap preserve context across
# boundaries far better than fixed-size character splits.
CHUNK_TOKENS = 350          # ~ target words per chunk
CHUNK_OVERLAP = 60          # words carried into the next chunk
BATCH_SIZE = 100            # vectors per Pinecone upsert
EMBED_BATCH = 64

# Folder name -> doc_type, mirroring the app's filter vocabulary.
DOC_TYPE_BY_DIR = {"books": "Books", "articles": "Articles", "reviews": "Reviews"}

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def doc_type_for(path, source_root):
    """Infer Books/Articles/Reviews from the immediate subfolder, if present."""
    rel = os.path.relpath(path, source_root)
    top = rel.split(os.sep)[0].lower()
    return DOC_TYPE_BY_DIR.get(top, "")


def extract_pages(pdf_path):
    """Yield (page_number, text) for each page. Lazy import so the app never needs pypdf."""
    from pypdf import PdfReader

    reader = PdfReader(pdf_path)
    for i, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if text:
            yield i, text


def chunk_page(text, chunk_words=CHUNK_TOKENS, overlap=CHUNK_OVERLAP):
    """Sentence-aware sliding window over a page's text.

    Greedily packs whole sentences up to ~chunk_words, then steps forward leaving
    ``overlap`` words of tail so ideas spanning a boundary aren't lost.
    """
    sentences = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    chunks, current, count = [], [], 0
    for sent in sentences:
        words = sent.split()
        if count + len(words) > chunk_words and current:
            chunks.append(" ".join(current))
            # carry the last `overlap` words into the next window
            tail = " ".join(current).split()[-overlap:]
            current, count = ([" ".join(tail)] if tail else []), len(tail)
        current.append(sent)
        count += len(words)
    if current:
        chunks.append(" ".join(current))
    return chunks


def iter_chunks(source_root):
    """Walk source PDFs and yield enriched per-chunk metadata records."""
    for root, _dirs, files in os.walk(source_root):
        for name in sorted(files):
            if not name.lower().endswith(".pdf"):
                continue
            path = os.path.join(root, name)
            filename = os.path.splitext(name)[0]
            doc_type = doc_type_for(path, source_root)
            year = parse_year(filename) or 0
            title = clean_title(filename)
            for page_no, page_text in extract_pages(path):
                for ci, chunk in enumerate(chunk_page(page_text)):
                    yield {
                        "id": f"{filename}|p{page_no}|c{ci}",
                        "text": chunk,
                        "filename": filename,
                        "title": title,
                        "doc_type": doc_type,
                        "year": year,
                        "page": page_no,
                    }


def ensure_index(pc, dimension, recreate):
    """Create the Pinecone index if missing (or recreate it on demand)."""
    from pinecone import ServerlessSpec

    existing = {ix["name"] for ix in pc.list_indexes()}
    if recreate and config.INDEX_NAME in existing:
        print(f"Deleting existing index '{config.INDEX_NAME}'...")
        pc.delete_index(config.INDEX_NAME)
        existing.discard(config.INDEX_NAME)
    if config.INDEX_NAME not in existing:
        print(f"Creating index '{config.INDEX_NAME}' (dim={dimension}, cosine)...")
        pc.create_index(
            name=config.INDEX_NAME,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return pc.Index(config.INDEX_NAME)


def embed_passages(model, texts):
    """Embed passage chunks. BGE-style encoders may need a passage-side prefix —
    add it here if config.EMBED_MODEL requires one (mirror QUERY_INSTRUCTION)."""
    return model.encode(
        texts, batch_size=EMBED_BATCH, show_progress_bar=False, normalize_embeddings=True
    )


def main():
    parser = argparse.ArgumentParser(description="Rebuild the Kantor Pinecone index.")
    parser.add_argument(
        "--source", required=True,
        help="Root folder of source PDFs, ideally with books/ articles/ reviews/ subfolders.",
    )
    parser.add_argument(
        "--recreate", action="store_true",
        help="Delete and recreate the index (required when the embedding dimension changes).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Chunk and count only; no upsert.")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer
    from tqdm import tqdm

    print(f"Loading embedder: {config.EMBED_MODEL}")
    model = SentenceTransformer(config.EMBED_MODEL)
    dimension = model.get_sentence_embedding_dimension()

    records = list(iter_chunks(args.source))
    print(f"Prepared {len(records)} chunks from {args.source}")
    if args.dry_run:
        return

    api_key = os.environ.get("PINECONE_API_KEY")
    if not api_key:
        sys.exit("PINECONE_API_KEY is not set.")

    from pinecone import Pinecone

    pc = Pinecone(api_key=api_key)
    index = ensure_index(pc, dimension, args.recreate)

    for start in tqdm(range(0, len(records), BATCH_SIZE), desc="Upserting"):
        batch = records[start : start + BATCH_SIZE]
        vectors = embed_passages(model, [r["text"] for r in batch])
        index.upsert(
            vectors=[
                (
                    r["id"],
                    vec.tolist(),
                    {
                        "text": r["text"],
                        "filename": r["filename"],
                        "title": r["title"],
                        "doc_type": r["doc_type"],
                        "year": r["year"],
                        "page": r["page"],
                    },
                )
                for r, vec in zip(batch, vectors)
            ]
        )
    print("Done.")


if __name__ == "__main__":
    main()

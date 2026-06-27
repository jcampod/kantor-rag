# Kantor RAG

> A RAG-powered research system for exploring the complete works of **J.R. Kantor**, the founder of interbehavioral psychology.

## Overview

Kantor RAG is a Streamlit web application that lets you semantically search through J.R. Kantor's entire body of work — 19 books, 91 articles, and 21 reviews spanning from 1915 to 1984. It uses vector embeddings and retrieval-augmented generation (RAG) to answer research questions grounded in the source texts, with citations.

## Features

- **Semantic search** across Kantor's complete works using sentence embeddings
- **Cross-encoder reranking** — candidates from the vector store are re-scored for true
  query–passage relevance before they reach the model, the main retrieval-quality lever
- **Relevance threshold with honest refusals** — when nothing in the corpus clearly
  addresses a question, the app says so and names the closest near-misses instead of
  answering over weak passages
- **Streaming, grounded answers** via Groq's Llama 3.3 70B, with `[Source X]` citations
- **Conversation memory** — ask follow-up questions; prior turns inform retrieval and answers
- **Filters** by document type (Books, Articles, Reviews) and by specific title
- **Source diversification** — results are drawn from multiple documents, not just one
- **Downloadable results** — export your query, answer, and sources as a text file
- Clean academic UI styled around Kantor's work

## Tech Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Vector database | Pinecone |
| Embeddings | `all-MiniLM-L6-v2` (sentence-transformers) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM | Groq API — Llama 3.3 70B |
| Language | Python |

## How retrieval works

```
query ──embed──▶ Pinecone ANN (top 30)
              ──▶ cross-encoder rerank
              ──▶ relevance threshold (refuse if nothing clears it)
              ──▶ diversify (max 2 chunks / document, keep top 8)
              ──▶ grounded, streamed answer with citations
```

Tuning lives in one place — `kantor/config.py` (model names, `RETRIEVE_K`, `FINAL_K`,
`RERANK_THRESHOLD`, the system prompt, etc.).

## Project structure

```
app.py                     # thin Streamlit UI
styles.css                 # all app styling
kantor/
  config.py                # models, retrieval tuning, prompt (single source of truth)
  catalog.py               # document catalog + filename → title/year helpers
  rag.py                   # retrieve · rerank · threshold · diversify · answer (no Streamlit)
  resources.py             # cached model/client loaders
  ui.py                    # header, sources, refusal, download rendering
ingest/
  ingest.py                # offline pipeline to (re)build the Pinecone index
  requirements-ingest.txt  # ingestion-only dependencies
```

## Getting Started

### Prerequisites

- Python 3.9+
- A [Pinecone](https://www.pinecone.io/) account and index named `kantor-rag`
- A [Groq](https://groq.com/) API key

### Installation

```bash
git clone https://github.com/jcampod/kantor-rag.git
cd kantor-rag
pip install -r requirements.txt
```

### Configuration

Copy the secrets template and fill in your API keys:

```bash
cp secrets_template.toml .streamlit/secrets.toml
```

Edit `.streamlit/secrets.toml`:

```toml
PINECONE_API_KEY = "your-pinecone-api-key"
GROQ_API_KEY = "your-groq-api-key"
```

### Run

```bash
streamlit run app.py
```

## Re-indexing the corpus

The live Pinecone index was built with `all-MiniLM-L6-v2` (384-dim). To rebuild it —
e.g. to upgrade the encoder or improve chunking — use the offline pipeline:

```bash
pip install -r ingest/requirements-ingest.txt
export PINECONE_API_KEY="your-pinecone-api-key"
python -m ingest.ingest --source ./corpus --recreate
```

Point `--source` at a folder of source PDFs, ideally with `books/`, `articles/`, and
`reviews/` subfolders (used to set `doc_type`). The script does page-aware extraction,
sentence-aware chunking with overlap, and richer metadata (clean title, parsed year).

To change the embedding model, edit `EMBED_MODEL` (and `QUERY_INSTRUCTION` for BGE-style
encoders) in `kantor/config.py`, then re-run with `--recreate` — the app and the index
stay in sync because both read the same config. `bge-small-en-v1.5` is a drop-in 384-dim
upgrade; `bge-base-en-v1.5` (768-dim) is stronger but requires recreating the index since
the dimension is immutable.

## Corpus

| Type | Count |
|---|---|
| Books | 19 |
| Articles | 91 |
| Reviews | 21 |
| **Total** | **131** |

Works span from 1915 to 1984 and cover Kantor's core contributions to interbehavioral psychology, psychological linguistics, the philosophy of science, and social psychology.

## License

This project is for research and educational purposes.

"""Retrieval-augmented generation pipeline for the Kantor corpus.

Pure logic: models and clients are passed in as arguments (leading-underscore names
so Streamlit's ``@st.cache_data`` skips hashing them). No Streamlit import here, so
the pipeline can be unit-tested without a running app.

Flow:
    embed query -> Pinecone ANN (RETRIEVE_K) -> cross-encoder rerank
    -> relevance threshold -> per-source diversification (FINAL_K)
    -> build context -> stream a grounded answer from Groq.
"""

from collections import defaultdict

from . import config
from .catalog import clean_title, parse_year


def _sigmoid(x):
    import math

    # Guard against overflow for very negative logits.
    if x < 0:
        z = math.exp(x)
        return z / (1.0 + z)
    return 1.0 / (1.0 + math.exp(-x))


def build_filter(doc_type, filename):
    """Translate UI selections into a Pinecone metadata filter (or None)."""
    if doc_type in (None, "All Types"):
        return None
    if filename and not filename.startswith("All ") and filename != "Select type first":
        return {
            "$and": [
                {"doc_type": {"$eq": doc_type}},
                {"filename": {"$eq": filename}},
            ]
        }
    return {"doc_type": {"$eq": doc_type}}


def retrieve(query, _index, _embedder, pinecone_filter=None, k=config.RETRIEVE_K):
    """Embed the query and pull up to ``k`` candidate chunks from Pinecone.

    Returns a list of plain dicts (not Pinecone SDK objects) so the result is
    cache-friendly and picklable.
    """
    text = config.QUERY_INSTRUCTION + query
    embedding = _embedder.encode(text).tolist()
    results = _index.query(
        namespace="",
        vector=embedding,
        top_k=k,
        include_metadata=True,
        filter=pinecone_filter,
    )
    candidates = []
    for match in results.matches:
        md = match.metadata or {}
        filename = md.get("filename", "Unknown")
        year = md.get("year") or parse_year(filename) or 0
        candidates.append(
            {
                "text": md.get("text", ""),
                "filename": filename,
                "title": clean_title(filename),
                "page": md.get("page", "?"),
                "doc_type": md.get("doc_type", ""),
                "year": year,
                "cosine_score": float(match.score),
                "rerank_score": None,
            }
        )
    return candidates


def rerank(query, candidates, _reranker):
    """Reorder candidates by cross-encoder relevance.

    Adds ``rerank_score`` (an unbounded logit) and ``relevance`` (sigmoid, 0-1) to
    each candidate, sorted best-first. ``cosine_score`` is preserved untouched for
    display — never format ``rerank_score`` as a percentage.
    """
    if not candidates:
        return []
    pairs = [(query, c["text"]) for c in candidates]
    scores = _reranker.predict(pairs, batch_size=16)
    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)
        c["relevance"] = _sigmoid(float(s))
    return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)


def diversify(ranked, max_per_source=config.MAX_PER_SOURCE):
    """Cap the number of chunks taken from any single document.

    Input must already be sorted best-first so the highest-scoring chunks survive.
    """
    counts = defaultdict(int)
    kept = []
    for c in ranked:
        source = c.get("filename", "Unknown")
        if counts[source] < max_per_source:
            kept.append(c)
            counts[source] += 1
    return kept


def select(query, _index, _embedder, _reranker, doc_type=None, filename=None):
    """End-to-end candidate selection: retrieve -> rerank -> threshold -> diversify.

    Returns ``(passages, near_misses)``:
      - ``passages``: up to FINAL_K diversified chunks to answer from (may be empty).
      - ``near_misses``: the top reranked titles when nothing clears the threshold,
        so the UI can explain *why* it is declining to answer.

    The relevance threshold is bypassed when a specific document is selected — the
    user explicitly asked to search it, so we surface whatever it has.
    """
    pinecone_filter = build_filter(doc_type, filename)
    specific_doc = bool(
        pinecone_filter and "$and" in pinecone_filter
    )

    candidates = retrieve(query, _index, _embedder, pinecone_filter)
    ranked = rerank(query, candidates, _reranker)

    if not ranked:
        return [], []

    if specific_doc:
        kept = diversify(ranked)[: config.FINAL_K]
        return kept, []

    relevant = [c for c in ranked if c["rerank_score"] >= config.RERANK_THRESHOLD]
    if not relevant:
        # Nothing is convincingly on-topic; report the closest near-misses instead.
        near = [
            {"title": c["title"], "year": c["year"], "relevance": c["relevance"]}
            for c in ranked[:3]
        ]
        return [], near

    kept = diversify(relevant)[: config.FINAL_K]
    return kept, []


def build_context(passages):
    """Render passages into the numbered context block and citation list."""
    context_parts = []
    reference_lines = []
    for i, p in enumerate(passages, 1):
        year = f", {p['year']}" if p.get("year") else ""
        context_parts.append(
            f"[Source {i}: {p['title']}{year}, p.{p['page']}]\n{p['text']}\n"
        )
        reference_lines.append(f"- Source {i}: {p['title']}{year}, page {p['page']}")
    return "\n".join(context_parts), "\n".join(reference_lines)


def _history_messages(history):
    """Compact prior turns into chat messages for follow-up coherence."""
    messages = []
    for turn in history[-config.HISTORY_TURNS :]:
        messages.append({"role": "user", "content": turn["query"]})
        messages.append({"role": "assistant", "content": turn["answer"]})
    return messages


def retrieval_query(history, question):
    """Build the text used for retrieval on a follow-up.

    Simple, dependency-free reformulation: prepend the most recent question so
    pronouns/ellipsis ("expand on that", "and his view of meaning?") still retrieve
    sensibly. The richer LLM-based condenser lives in ``condense_query`` and is
    gated by ``config.CONDENSE_ENABLED``.
    """
    if not history:
        return question
    last = history[-1]["query"]
    return f"{last} {question}"


def condense_query(_groq, history, question):
    """LLM rewrite of a follow-up into a standalone retrieval query (optional)."""
    if not history:
        return question
    convo = "\n".join(
        f"Q: {t['query']}" for t in history[-config.HISTORY_TURNS :]
    )
    resp = _groq.chat.completions.create(
        model=config.GROQ_MODEL,
        temperature=0.0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Rewrite the follow-up question as a standalone search query, "
                    "resolving pronouns and references using the prior questions. "
                    "Return only the rewritten query, nothing else."
                ),
            },
            {
                "role": "user",
                "content": f"Prior questions:\n{convo}\n\nFollow-up: {question}",
            },
        ],
    )
    return resp.choices[0].message.content.strip() or question


def answer_stream(_groq, query, history, context, source_references):
    """Yield answer token strings from Groq (for ``st.write_stream``).

    Groq streams ``ChatCompletionChunk`` objects; we unwrap each delta to a string
    so Streamlit can render incrementally.
    """
    messages = [
        {
            "role": "system",
            "content": config.SYSTEM_PROMPT.format(source_references=source_references),
        }
    ]
    messages.extend(_history_messages(history))
    messages.append(
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
    )

    stream = _groq.chat.completions.create(
        model=config.GROQ_MODEL,
        temperature=config.TEMPERATURE,
        messages=messages,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta

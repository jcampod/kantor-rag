"""Central configuration for the Kantor RAG system.

Single source of truth for model names, retrieval tuning, and prompts. This module
imports nothing from Streamlit so that the offline ingestion script (``ingest/ingest.py``)
can read ``EMBED_MODEL`` and stay in sync with the running app.
"""

# --- Vector store -----------------------------------------------------------
INDEX_NAME = "kantor-rag"

# --- Embedding model --------------------------------------------------------
# Must match the model the Pinecone index was built with. The live index is
# 384-dim all-MiniLM-L6-v2. A future re-index (see ingest/) can upgrade this to
# bge-small-en-v1.5 (also 384-dim, drop-in) or bge-base-en-v1.5 (768-dim, requires
# recreating the index). When that happens, flip EMBED_MODEL here and both the app
# and the ingestion script follow automatically.
EMBED_MODEL = "all-MiniLM-L6-v2"

# Some encoders (e.g. BGE) expect an instruction prefix on the *query* side only.
# MiniLM does not, so this is empty today; the ingestion script and the app both
# read it so they never drift. Example for BGE:
#   "Represent this sentence for searching relevant passages: "
QUERY_INSTRUCTION = ""

# --- Reranker (cross-encoder) ----------------------------------------------
# Ships with sentence-transformers (no extra dependency). Reorders the candidate
# passages by true query-passage relevance — the main quality lever available
# without re-embedding the corpus.
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# --- Answer model (Groq) ----------------------------------------------------
# Groq deprecates model IDs periodically; if this 404s, swap to a current one
# (e.g. "llama-3.1-70b-versatile") here.
GROQ_MODEL = "llama-3.3-70b-versatile"
TEMPERATURE = 0.2

# --- Retrieval tuning -------------------------------------------------------
RETRIEVE_K = 30        # candidates pulled from Pinecone before reranking
FINAL_K = 8            # passages kept after rerank + diversification
MAX_PER_SOURCE = 2     # cap chunks from any single document (source diversity)

# Cross-encoder relevance cutoff. The reranker emits an unbounded logit; a value
# around 0 corresponds to sigmoid(logit) == 0.5 ("more relevant than not").
# Tune in the 0 -> +2 range. Used only for the "is there anything relevant?"
# refusal decision on all-corpus queries (bypassed when a single document is
# explicitly selected — see rag.select).
RERANK_THRESHOLD = 0.0

# --- Conversation memory ----------------------------------------------------
HISTORY_TURNS = 4      # prior Q/A pairs retained for context
# When True, follow-up questions are rewritten into a standalone retrieval query
# via an extra LLM call. Off by default — simple concatenation works well and
# avoids a per-turn LLM round-trip. Flip on if follow-up retrieval looks weak.
CONDENSE_ENABLED = False

# --- Prompt -----------------------------------------------------------------
SYSTEM_PROMPT = """You are a scholar specializing in J.R. Kantor's interbehavioral psychology.

Answer the user's question using ONLY the provided context passages. The passages are
drawn from Kantor's own books, articles, and reviews (1915-1984).

Guidelines:
- Cite every claim with [Source X] notation matching the numbered sources below.
- When relevant, note the publication year so the reader can place an idea within the
  development of Kantor's thought.
- Synthesize across multiple sources when they bear on the question; don't just quote one.
- If the passages do not contain enough to answer, say so plainly and explain what is
  missing — do NOT invent facts or cite sources that were not provided.
- Never fabricate a [Source X] reference that is not in the list.

Available sources:
{source_references}"""

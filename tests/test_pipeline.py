"""Offline unit tests for the Kantor RAG core.

These exercise the pure logic with lightweight stubs — no network, no Streamlit,
no torch/Pinecone needed. Run with:  python -m pytest tests/  (or: python tests/test_pipeline.py)
"""

import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kantor import config, rag
from kantor.catalog import DOCUMENT_CATALOG, clean_title, parse_year
from ingest import ingest


# --- stubs ------------------------------------------------------------------
class _Match:
    def __init__(self, score, md):
        self.score, self.metadata = score, md


class _Results:
    def __init__(self, matches):
        self.matches = matches


class StubIndex:
    def query(self, **_kw):
        return _Results(
            [
                _Match(0.9, {"text": "on interbehavior and the stimulus function",
                             "filename": "1959.Interbehavioral Psychology - J. R. Kantor",
                             "page": 12, "doc_type": "Books", "year": 1959}),
                _Match(0.8, {"text": "an unrelated passage about cooking dinner",
                             "filename": "1959.Interbehavioral Psychology - J. R. Kantor",
                             "page": 40, "doc_type": "Books", "year": 1959}),
                _Match(0.7, {"text": "meaning and reference in language",
                             "filename": "1936 Concerning Physical Analogies in Psychology",
                             "page": 3, "doc_type": "Articles", "year": 0}),
                _Match(0.6, {"text": "interbehavior stimulus third chunk same book",
                             "filename": "1959.Interbehavioral Psychology - J. R. Kantor",
                             "page": 55, "doc_type": "Books", "year": 1959}),
            ]
        )


class StubEmbedder:
    def encode(self, _text):
        class _Vec(list):
            def tolist(self):
                return list(self)
        return _Vec([0.1, 0.2, 0.3])


class StubReranker:
    """Score by keyword overlap so ordering is deterministic and testable."""
    def predict(self, pairs, batch_size=16):
        return [float(len(set(q.lower().split()) & set(t.lower().split()))) * 2 - 3
                for q, t in pairs]


IDX, EMB, RR = StubIndex(), StubEmbedder(), StubReranker()


# --- catalog ----------------------------------------------------------------
def test_parse_year_handles_separators():
    assert parse_year("1959.Interbehavioral Psychology - J. R. Kantor") == 1959
    assert parse_year("1980_Manifesto of interbehavioral psychology") == 1980  # underscore
    assert parse_year("1917 Intelligence and mental tests") == 1917
    assert parse_year("Interbehavioral philosophy - J. R. Kantor") is None


def test_clean_title_strips_author_and_year():
    assert clean_title("1959.Interbehavioral Psychology - J. R. Kantor") == "Interbehavioral Psychology"
    assert clean_title("1980_Manifesto of interbehavioral psychology") == "Manifesto of interbehavioral psychology"


def test_catalog_counts_stable():
    assert len(DOCUMENT_CATALOG["Books"]) == 19
    assert len(DOCUMENT_CATALOG["Articles"]) == 86
    assert len(DOCUMENT_CATALOG["Reviews"]) == 20


# --- rag --------------------------------------------------------------------
def test_build_filter():
    assert rag.build_filter("All Types", None) is None
    assert rag.build_filter("Books", "All Books") == {"doc_type": {"$eq": "Books"}}
    f = rag.build_filter("Books", "1959.Interbehavioral Psychology - J. R. Kantor")
    assert "$and" in f


def test_retrieve_returns_dicts_with_year_fallback():
    cands = rag.retrieve("interbehavior stimulus", IDX, EMB)
    assert len(cands) == 4
    # year 0 in metadata is backfilled from the filename
    article = next(c for c in cands if c["doc_type"] == "Articles")
    assert article["year"] == 1936


def test_rerank_orders_and_bounds_relevance():
    cands = rag.retrieve("interbehavior stimulus function", IDX, EMB)
    ranked = rag.rerank("interbehavior stimulus function", cands, RR)
    assert ranked[0]["rerank_score"] >= ranked[-1]["rerank_score"]
    assert all(0.0 <= c["relevance"] <= 1.0 for c in ranked)


def test_diversify_caps_per_source():
    cands = rag.retrieve("interbehavior stimulus", IDX, EMB)
    ranked = rag.rerank("interbehavior stimulus", cands, RR)
    kept = rag.diversify(ranked, max_per_source=2)
    assert max(Counter(c["filename"] for c in kept).values()) <= 2


def test_select_refuses_with_near_misses_when_nothing_relevant():
    passages, near = rag.select("xyzzy quantum chromodynamics", IDX, EMB, RR, "All Types", None)
    assert passages == []
    assert len(near) == 3 and "title" in near[0]


def test_select_specific_doc_bypasses_threshold():
    passages, near = rag.select(
        "xyzzy", IDX, EMB, RR, "Books", "1959.Interbehavioral Psychology - J. R. Kantor"
    )
    assert passages and near == []


def test_build_context_numbers_sources():
    passages, _ = rag.select("interbehavior stimulus function", IDX, EMB, RR, "All Types", None)
    ctx, refs = rag.build_context(passages)
    assert "[Source 1" in ctx and "Source 1" in refs


def test_retrieval_query_concatenates_followup():
    q = rag.retrieval_query([{"query": "what is the setting factor", "answer": "..."}], "expand on that")
    assert "setting factor" in q and "expand on that" in q


# --- ingest -----------------------------------------------------------------
def test_chunk_page_overlaps():
    text = " ".join(f"Sentence {i} about the psychological event." for i in range(40))
    chunks = ingest.chunk_page(text, chunk_words=50, overlap=10)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 70 for c in chunks)  # chunk_words + overlap slack


def test_doc_type_for_subfolder():
    assert ingest.doc_type_for("/x/books/1959 foo.pdf", "/x") == "Books"
    assert ingest.doc_type_for("/x/misc/foo.pdf", "/x") == ""


if __name__ == "__main__":
    funcs = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in funcs:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(funcs)} tests passed")

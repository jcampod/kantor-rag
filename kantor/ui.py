"""Streamlit rendering helpers: CSS injection, header, sources, starter prompts."""

import os
import html

import streamlit as st

_CSS_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "styles.css")

# A few representative questions to seed first-time users.
STARTER_QUESTIONS = [
    "What is the setting factor in interbehavioral psychology?",
    "How did Kantor define the psychological event?",
    "What was Kantor's critique of brain-centered psychology?",
]


def load_css():
    """Inject the stylesheet once. Falls back silently if the file is missing."""
    try:
        with open(_CSS_PATH, "r", encoding="utf-8") as fh:
            css = fh.read()
    except OSError:
        return
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_header(image_url):
    st.markdown(
        f"""
<div class="custom-header">
    <div class="header-text">
        <h1>J.R. Kantor Research System</h1>
        <p>Search through Kantor's complete works on interbehavioral psychology</p>
    </div>
    <img src="{image_url}" class="header-image">
</div>
""",
        unsafe_allow_html=True,
    )


def _source_label(num, p):
    type_badge = f"[{p['doc_type']}] " if p.get("doc_type") else ""
    year_badge = f"({p['year']}) " if p.get("year") else ""
    relevance = p.get("relevance")
    pct = f" · {relevance:.0%} match" if relevance is not None else ""
    return f"Source {num}: {type_badge}{year_badge}{p['title']} — p.{p['page']}{pct}"


def render_sources(passages):
    """Render each retrieved passage in an expander, ordered as given (by relevance)."""
    if not passages:
        return
    st.markdown("### Sources")
    for i, p in enumerate(passages, 1):
        with st.expander(_source_label(i, p)):
            st.markdown(
                f'<div class="source-text">{html.escape(p["text"])}</div>',
                unsafe_allow_html=True,
            )


def render_refusal(near_misses):
    """Explain a no-answer outcome, naming the closest near-miss documents."""
    msg = (
        "I couldn't find passages in the corpus that clearly address your question. "
        "Try rephrasing, or broaden the filters."
    )
    if near_misses:
        titles = ", ".join(
            f"{n['title']}" + (f" ({n['year']})" if n.get("year") else "")
            for n in near_misses
        )
        msg += f"<br><br><em>Closest matches were: {html.escape(titles)} — but none clearly answer it.</em>"
    st.markdown(f'<div class="refusal-box">{msg}</div>', unsafe_allow_html=True)


def build_download_text(query, doc_type, title_filter, answer, passages):
    """Assemble the plain-text export of a query, its answer, and its sources."""
    out = (
        f"QUERY: {query}\n"
        f"FILTERS: Type={doc_type}, Document={title_filter or 'All'}\n\n"
        f"ANSWER:\n{answer}\n\nSOURCES:\n"
    )
    bar = "=" * 60
    for i, p in enumerate(passages, 1):
        year = f"({p['year']}) " if p.get("year") else ""
        rel = p.get("relevance")
        rel_line = f"Relevance: {rel:.0%}\n" if rel is not None else ""
        out += (
            f"\n{bar}\nSource {i}: [{p['doc_type']}] {year}{p['title']} — Page {p['page']}\n"
            f"{rel_line}{bar}\n{p['text']}\n"
        )
    return out

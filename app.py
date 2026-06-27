"""J.R. Kantor Research System — Streamlit UI.

Thin presentation layer over the retrieval/answer pipeline in the ``kantor`` package:
embed -> Pinecone -> cross-encoder rerank -> threshold -> diversify -> grounded,
streamed answer with citations and conversation memory.
"""

import streamlit as st

from kantor import config, rag, ui
from kantor.catalog import DOCUMENT_CATALOG
from kantor.resources import get_index, get_groq, get_embedder, get_reranker

IMAGE_URL = "https://raw.githubusercontent.com/jcampod/kantor-rag/main/kantor.png"

st.set_page_config(
    page_title="J.R. Kantor Research System",
    page_icon="📖",
    layout="centered",
    initial_sidebar_state="collapsed",
)

ui.load_css()
ui.render_header(IMAGE_URL)

# Resources (cached once per process).
index = get_index()
groq_client = get_groq()
embedder = get_embedder()
reranker = get_reranker()

# Session state.
st.session_state.setdefault("history", [])
st.session_state.setdefault("last_processed_query", None)
st.session_state.setdefault("query_box", "")


@st.cache_data(show_spinner=False)
def select_passages(query, doc_type, filename, _index, _embedder, _reranker):
    """Cached retrieval+rerank+threshold. Model args are underscore-prefixed so
    Streamlit keys the cache on (query, doc_type, filename) only."""
    return rag.select(query, _index, _embedder, _reranker, doc_type, filename)


def _set_query(text):
    """on_click callback — runs before the script reruns, so writing to the
    widget-keyed state is allowed (unlike modifying it mid-script)."""
    st.session_state.query_box = text


def _clear_topic():
    st.session_state.history = []
    st.session_state.last_processed_query = None
    st.session_state.query_box = ""


# --- Search input -----------------------------------------------------------
search_col, btn_col = st.columns([8, 1])
with search_col:
    # Bound to session_state["query_box"] via key; starter buttons set it directly.
    query = st.text_input(
        "Search",
        key="query_box",
        placeholder="Enter your research question...",
        label_visibility="collapsed",
    )
with btn_col:
    search_clicked = st.button("⌕", help="Search", use_container_width=True)

# Starter questions (only before the first answered turn).
if not st.session_state.history:
    st.markdown('<div class="starter-row">', unsafe_allow_html=True)
    st.markdown('<p class="filter-label">Try asking</p>', unsafe_allow_html=True)
    starter_cols = st.columns(len(ui.STARTER_QUESTIONS))
    for col, q in zip(starter_cols, ui.STARTER_QUESTIONS):
        with col:
            st.button(q, key=f"starter_{hash(q)}", on_click=_set_query, args=(q,))
    st.markdown("</div>", unsafe_allow_html=True)

# --- Filters ----------------------------------------------------------------
st.markdown('<p class="filter-label">Filters (optional)</p>', unsafe_allow_html=True)
filter_col1, filter_col2 = st.columns(2)
with filter_col1:
    doc_type = st.selectbox(
        "Document Type",
        ["All Types", "Books", "Articles", "Reviews"],
        index=0,
        label_visibility="collapsed",
    )
with filter_col2:
    if doc_type != "All Types":
        titles = ["All " + doc_type] + sorted(DOCUMENT_CATALOG.get(doc_type, []))
        title_filter = st.selectbox(
            "Specific Document", titles, index=0, label_visibility="collapsed"
        )
    else:
        title_filter = st.selectbox(
            "Specific Document",
            ["Select type first"],
            index=0,
            disabled=True,
            label_visibility="collapsed",
        )

# "New topic" clear button, shown once a conversation exists.
if st.session_state.history:
    st.markdown('<div class="clear-row">', unsafe_allow_html=True)
    st.button("✕ New topic", key="clear_history", on_click=_clear_topic)
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("---")


def _should_run(q):
    """Run only when the user submits something new — avoids re-answering (and
    appending duplicate history) on every incidental Streamlit rerun."""
    if not q:
        return False
    if search_clicked:
        return True
    return q != st.session_state.last_processed_query


# --- Answer -----------------------------------------------------------------
if _should_run(query):
    st.session_state.last_processed_query = query
    history = st.session_state.history

    try:
        # Reformulate follow-ups so pronouns/ellipsis still retrieve well.
        if config.CONDENSE_ENABLED and history:
            search_text = rag.condense_query(groq_client, history, query)
        else:
            search_text = rag.retrieval_query(history, query)

        with st.spinner("Searching the corpus..."):
            passages, near_misses = select_passages(
                search_text, doc_type, title_filter, index, embedder, reranker
            )

        if passages:
            context, source_refs = rag.build_context(passages)

            st.markdown("### Answer")
            with st.container(key="answer"):
                answer = st.write_stream(
                    rag.answer_stream(
                        groq_client, query, history, context, source_refs
                    )
                )

            # Record the turn (bounded) for follow-up context.
            history.append({"query": query, "answer": answer})
            del history[: max(0, len(history) - config.HISTORY_TURNS)]

            st.download_button(
                label="📥 Download Results",
                data=ui.build_download_text(
                    query, doc_type, title_filter, answer, passages
                ),
                file_name="kantor_search.txt",
                mime="text/plain",
            )

            ui.render_sources(passages)
        else:
            ui.render_refusal(near_misses)

    except Exception:
        st.error(
            "Something went wrong while answering. Please try again in a moment."
        )

# Previous turns, kept discoverable without cluttering the single-shot view.
if len(st.session_state.history) > 1:
    with st.expander("Previous questions in this session"):
        for turn in st.session_state.history[:-1]:
            st.markdown(f"**Q:** {turn['query']}")

# --- Footer -----------------------------------------------------------------
st.markdown(
    '<p class="footer-caption">19 Books • 91 Articles • 21 Reviews • 1915–1984</p>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="footer-caption"><a href="https://interbehavioral.com/contact/" '
    'target="_blank" style="color: #b8232f;">Provide feedback</a></p>',
    unsafe_allow_html=True,
)

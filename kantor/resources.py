"""Cached resource loaders (Streamlit-aware).

Kept separate from ``rag.py`` so the pipeline logic stays import-safe and testable
without a Streamlit runtime. Each loader is wrapped in ``@st.cache_resource`` so the
models/clients are instantiated once per server process, not once per rerun.
"""

import streamlit as st
from pinecone import Pinecone
from groq import Groq
from sentence_transformers import SentenceTransformer, CrossEncoder

from . import config


@st.cache_resource(show_spinner=False)
def get_index():
    pc = Pinecone(api_key=st.secrets["PINECONE_API_KEY"])
    return pc.Index(config.INDEX_NAME)


@st.cache_resource(show_spinner=False)
def get_groq():
    return Groq(api_key=st.secrets["GROQ_API_KEY"])


@st.cache_resource(show_spinner=False)
def get_embedder():
    return SentenceTransformer(config.EMBED_MODEL)


@st.cache_resource(show_spinner=False)
def get_reranker():
    return CrossEncoder(config.RERANK_MODEL, max_length=512)

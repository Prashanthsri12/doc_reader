import streamlit as st
from ui.upload_section import render_upload_section
from ui.qa_section import render_qa_section

st.set_page_config(
    page_title="Doc RAG",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Global state defaults ──────────────────────────────────────────────────────
if "processed" not in st.session_state:
    st.session_state.processed = False
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "doc_meta" not in st.session_state:
    st.session_state.doc_meta = {}

# ── Layout ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    render_upload_section()

render_qa_section()

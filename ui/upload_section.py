import os
import tempfile
import streamlit as st


def render_upload_section():
    st.title("📄 Doc RAG")
    st.caption("Upload a PDF, process it, then ask questions.")

    st.divider()

    # ── File uploader ──────────────────────────────────────────────────────────
    uploaded_file = st.file_uploader(
        "Choose a PDF",
        type=["pdf"],
        help="Only PDF files are supported.",
        key="pdf_uploader",
    )

    # Reset state if a new file is uploaded
    if uploaded_file and uploaded_file.name != st.session_state.doc_meta.get("name"):
        st.session_state.processed = False
        st.session_state.vectorstore = None
        st.session_state.chat_history = []
        st.session_state.doc_meta = {}

    if uploaded_file:
        size_kb = uploaded_file.size / 1024
        size_str = f"{size_kb:.1f} KB" if size_kb < 1024 else f"{size_kb/1024:.1f} MB"
        st.info(f"**{uploaded_file.name}** · {size_str}")

    st.divider()

    # ── Process button ─────────────────────────────────────────────────────────
    process_disabled = uploaded_file is None or st.session_state.processed
    btn_label = "✅ Already Processed" if st.session_state.processed else "⚡ Process Document"

    if st.button(btn_label, disabled=process_disabled, use_container_width=True, type="primary"):
        _run_pipeline(uploaded_file)

    # ── Pipeline status (shown after processing) ───────────────────────────────
    if st.session_state.processed and st.session_state.doc_meta:
        st.divider()
        meta = st.session_state.doc_meta
        st.markdown("**Pipeline Summary**")
        col1, col2 = st.columns(2)
        col1.metric("Chunks", meta.get("num_chunks", "–"))
        col2.metric("Vectors stored", meta.get("num_chunks", "–"))
        st.caption(f"DB path: `{meta.get('db_path', '–')}`")


def _run_pipeline(uploaded_file):
    """Save PDF to a temp file and run the ingestion pipeline with live progress."""
    # Lazy import so the app doesn't crash if heavy deps aren't installed
    from ingestion.pipeline import (
        partition_document,
        create_chunks_by_title,
        summarise_chunks,
        create_vector_store,
    )

    # Persist directory tied to the filename so reruns reuse the same DB
    safe_name = "".join(c if c.isalnum() else "_" for c in uploaded_file.name)
    persist_dir = os.path.join("chroma_db", safe_name)

    progress_bar = st.progress(0, text="Starting pipeline…")
    status = st.empty()

    try:
        # ── Write upload to temp file ──────────────────────────────────────────
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        # ── Step 1: Partition ──────────────────────────────────────────────────
        status.info("📄 Step 1/4 — Extracting elements from PDF…")
        progress_bar.progress(5, text="Extracting elements…")
        elements = partition_document(tmp_path)
        progress_bar.progress(25, text=f"Extracted {len(elements)} elements")

        # ── Step 2: Chunk ──────────────────────────────────────────────────────
        status.info("🔨 Step 2/4 — Creating smart chunks…")
        progress_bar.progress(30, text="Chunking…")
        chunks = create_chunks_by_title(elements)
        progress_bar.progress(45, text=f"Created {len(chunks)} chunks")

        # ── Step 3: Summarise ──────────────────────────────────────────────────
        status.info("🧠 Step 3/4 — Summarising chunks with AI… (this may take a while)")
        progress_bar.progress(50, text="Summarising chunks…")
        summarised = summarise_chunks(chunks)
        progress_bar.progress(75, text=f"Summarised {len(summarised)} chunks")

        # ── Step 4: Vector store ───────────────────────────────────────────────
        status.info("🔮 Step 4/4 — Embedding and storing in ChromaDB…")
        progress_bar.progress(80, text="Creating vector store…")
        vectorstore = create_vector_store(summarised, persist_directory=persist_dir)
        progress_bar.progress(100, text="Done!")

        # ── Persist to session ─────────────────────────────────────────────────
        st.session_state.vectorstore = vectorstore
        st.session_state.processed = True
        st.session_state.doc_meta = {
            "name": uploaded_file.name,
            "num_chunks": len(summarised),
            "db_path": persist_dir,
        }

        status.success(f"✅ Pipeline complete — {len(summarised)} chunks ready for Q&A!")

    except Exception as e:
        status.error(f"❌ Pipeline failed: {e}")
        progress_bar.empty()
        raise

    finally:
        # Clean up temp file
        if "tmp_path" in dir() and os.path.exists(tmp_path):
            os.unlink(tmp_path)

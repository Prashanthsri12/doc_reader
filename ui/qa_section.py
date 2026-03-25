import json
import streamlit as st
from qa.chain import answer_question


def render_qa_section():
    st.header("Q&A")

    if not st.session_state.processed:
        st.info("Upload and process a PDF in the sidebar to start asking questions.")
        return

    # ── Chat history display ───────────────────────────────────────────────────
    for turn in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(turn["question"])

        with st.chat_message("assistant"):
            st.write(turn["answer"])
            _render_sources(turn.get("sources", []))

    # ── Input ──────────────────────────────────────────────────────────────────
    user_question = st.chat_input("Ask a question about your document…")

    if user_question:
        with st.chat_message("user"):
            st.write(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    result = answer_question(
                        question=user_question,
                        vectorstore=st.session_state.vectorstore,
                    )
                    answer = result["answer"]
                    sources = result.get("sources", [])
                except Exception as e:
                    answer = f"❌ Something went wrong: {e}"
                    sources = []

            st.write(answer)
            _render_sources(sources)

        # Persist turn
        st.session_state.chat_history.append({
            "question": user_question,
            "answer": answer,
            "sources": sources,
        })

    # ── Clear chat button ──────────────────────────────────────────────────────
    if st.session_state.chat_history:
        if st.button("🗑️ Clear chat", use_container_width=False):
            st.session_state.chat_history = []
            st.rerun()


def _render_sources(sources: list):
    """Render retrieved source chunks in an expander."""
    if not sources:
        return

    with st.expander(f"📎 {len(sources)} source chunk(s) used"):
        for i, src in enumerate(sources):
            st.markdown(f"**Chunk {i + 1}**")

            # Show a preview of what was stored in page_content
            content_preview = src.get("page_content", "")[:400]
            st.caption(content_preview + ("…" if len(src.get("page_content", "")) > 400 else ""))

            # If original_content metadata exists, optionally show raw details
            raw_meta = src.get("original_content")
            if raw_meta:
                try:
                    meta = json.loads(raw_meta)
                    tags = []
                    if meta.get("tables_html"):
                        tags.append(f"🗂 {len(meta['tables_html'])} table(s)")
                    if meta.get("images_base64"):
                        tags.append(f"🖼 {len(meta['images_base64'])} image(s)")
                    if tags:
                        st.caption("  ·  ".join(tags))
                except Exception:
                    pass

            if i < len(sources) - 1:
                st.divider()

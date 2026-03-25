import json
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain.retrievers import EnsembleRetriever, BM25Retriever


SYSTEM_PROMPT = """You are a helpful assistant that answers questions strictly based on the provided document context.

Rules:
- Only use information from the CONTEXT sections below.
- If the answer is not in the context, say "I couldn't find that in the document."
- Be concise but complete. Cite relevant details from the context.
- If tables or structured data are relevant, describe them clearly.
"""

def answer_question(question: str, vectorstore, top_k: int = 4) -> dict:
    """
    Retrieve relevant chunks and generate an answer using GPT-4o.

    Returns:
        {
            "answer": str,
            "sources": [{"page_content": str, "original_content": str | None}]
        }
    """
    # ── Vector Retriever (Semantic Search/Dense Retrieval) ─────────────────────
    vector_retriever  = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )

    # ── BM25 Retriever (Keyword Search/Sparse Retrieval) ───────────────────────
    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = top_k

    # ── Hybrid Retriever (Combination) ─────────────────────────────────────────
    hybrid_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.7, 0.3]  # Equal weight to vector and keyword search
    )

    docs = hybrid_retriever.invoke(question)
    # ── Build context string ───────────────────────────────────────────────────
    context_parts = []
    for i, doc in enumerate(docs):
        context_parts.append(f"--- CONTEXT {i+1} ---\n{doc.page_content}")

    context_str = "\n\n".join(context_parts)

    # ── Build messages ─────────────────────────────────────────────────────────
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"{context_str}\n\nQUESTION: {question}"),
    ]

    # ── Call LLM ──────────────────────────────────────────────────────────────
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    response = llm.invoke(messages)

    # ── Format sources for UI ──────────────────────────────────────────────────
    sources = []
    for doc in docs:
        sources.append({
            "page_content": doc.page_content,
            "original_content": doc.metadata.get("original_content"),
        })

    return {
        "answer": response.content,
        "sources": sources,
    }

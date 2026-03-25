# Doc RAG — PDF Ingestion + Q&A

A Streamlit app that wraps your ingestion pipeline and provides a chat interface for Q&A over processed PDFs.

## Project structure

```
rag_app/
├── app.py                  # Streamlit entry point
├── requirements.txt
├── .env                    # OPENAI_API_KEY goes here
│
├── ingestion/
│   ├── __init__.py
│   └── pipeline.py         # ← paste your existing pipeline here
│
├── qa/
│   ├── __init__.py
│   └── chain.py            # retrieval + GPT-4o answer generation
│
└── ui/
    ├── __init__.py
    ├── upload_section.py   # sidebar: upload + pipeline progress
    └── qa_section.py       # main panel: chat history + input
```

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your OpenAI API key
echo "OPENAI_API_KEY=sk-..." > .env

# 4. Drop your pipeline.py into ingestion/
cp /path/to/your/pipeline.py ingestion/pipeline.py

# 5. Run the app
streamlit run app.py
```

## How it works

1. **Upload** — user picks a PDF in the sidebar
2. **Process** — clicking the button runs 4 pipeline steps with a live progress bar:
   - Extract elements (unstructured `partition_pdf`)
   - Chunk by title
   - AI summarise (GPT-4o, vision-enabled for tables/images)
   - Embed + store (ChromaDB, cosine similarity)
3. **Q&A** — chat input in the main panel; each answer shows the source chunks used

## Session state keys

| Key | Type | Purpose |
|---|---|---|
| `processed` | `bool` | Gates the Q&A section |
| `vectorstore` | `Chroma` | Live handle to the vector store |
| `chat_history` | `list[dict]` | `{question, answer, sources}` per turn |
| `doc_meta` | `dict` | `{name, num_chunks, db_path}` |

## Customising retrieval

In `qa/chain.py`, adjust `top_k` (default 4) to control how many chunks are retrieved per query.
The retriever uses cosine similarity — the same distance metric set in your `create_vector_store` call.

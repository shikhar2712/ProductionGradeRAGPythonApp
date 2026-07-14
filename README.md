# ProductionGradeRAGPythonApp

A minimal, event-driven **RAG (Retrieval-Augmented Generation)** service for asking
questions over uploaded PDFs.

- **Streamlit** — upload PDFs and ask questions (thin UI, emits events + polls results).
- **Inngest + FastAPI/Uvicorn** — durable, step-based workflows for ingestion and querying.
- **LlamaIndex** — PDF loading and sentence-based chunking.
- **OpenAI** — `text-embedding-3-large` embeddings + `gpt-4o-mini` answer generation.
- **Qdrant** — vector storage and similarity search.

## Architecture

```
Streamlit (streamlit_app.py)
   │  send_sync(rag/ingest_pdf | rag/query_pdf_ai)
   ▼
Inngest Dev Server (:8288) ── invokes ──► FastAPI app (main.py, /api/inngest)
   ▲  poll GET /events/{id}/runs                 │
   └────────────────────────────────────────────┤
                                                 ├─ data_loader.py  (LlamaIndex + OpenAI embeddings)
                                                 └─ vector_db.py    (Qdrant :6333)
```

## Prerequisites

- Python >= 3.9 and [`uv`](https://docs.astral.sh/uv/)
- A running **Qdrant** (e.g. `docker run -p 6333:6333 qdrant/qdrant`)
- The **Inngest dev server** (`npx inngest-cli@latest dev`)
- An **OpenAI API key**

## Setup

```bash
cp .env.example .env      # then fill in OPENAI_API_KEY
uv sync
```

## Environment variables

| Variable           | Required | Default                        | Purpose                                            |
|--------------------|----------|--------------------------------|----------------------------------------------------|
| `OPENAI_API_KEY`   | yes      | —                              | Embeddings + chat completions                      |
| `QDRANT_URL`       | no       | `http://localhost:6333`        | Qdrant instance holding the `docs` collection      |
| `INNGEST_API_BASE` | no       | `http://127.0.0.1:8288/v1`     | Inngest dev-server REST API the UI polls           |

## Running (four processes)

```bash
# 1. Qdrant
docker run -p 6333:6333 qdrant/qdrant

# 2. FastAPI app that serves the Inngest functions
uv run uvicorn main:app --reload --port 8000

# 3. Inngest dev server (discovers the app above)
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest

# 4. Streamlit UI
uv run streamlit run streamlit_app.py
```

Open the Streamlit URL, upload a PDF (ingestion is throttled to 2/min and
rate-limited to 1 per source every 4h), then ask a question.

## Notes

- Embedding dimensionality (**3072**, `text-embedding-3-large`) must match the
  Qdrant collection. If you switch embedding models, recreate the `docs` collection.
- All heavy work runs inside Inngest steps so it can be retried durably.

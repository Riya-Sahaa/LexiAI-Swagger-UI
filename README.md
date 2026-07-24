# LexiAI – Intelligent Legal Document Assistant

LexiAI is a source-grounded legal-document assistant. Upload a PDF, DOCX, or TXT file, index it into ChromaDB, then search, summarize, or ask questions about its contents. It is an informational tool and does not provide legal advice.

## Features

- Document ingestion with text extraction and light preprocessing
- Sentence Transformer embeddings and ChromaDB vector search
- Retrieval-Augmented Generation (RAG) with numbered source citations
- Extractive fallback summaries and optional OpenAI-compatible LLM generation
- PostgreSQL-backed document metadata (SQLite is available for quick local use)
- Docker Compose setup for the API and PostgreSQL

## Quick start

```bash
cp .env.example .env
docker compose up --build
```

Open `http://localhost:8000/docs` for the interactive API.

For LLM-powered answers, set `LLM_API_KEY` and optionally `LLM_BASE_URL` / `LLM_MODEL` in `.env`. Without these values, LexiAI still indexes, searches, and returns extractive answers from retrieved passages.

## Example API flow

```bash
curl -F "file=@agreement.pdf" http://localhost:8000/documents
curl "http://localhost:8000/documents"
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" -d '{"question":"When does the agreement terminate?"}'
```

## Environment variables

See `.env.example`. `DATABASE_URL` defaults to a SQLite file for local development; Docker overrides it to PostgreSQL.


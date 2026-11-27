---
title: ReRAG
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# ReRAG Backend

FastAPI backend for **ReRAG**, a document question-answering assistant. It
ingests PDFs and answers questions with a corrective RAG (CRAG) pipeline built
on LangGraph: retrieve, rerank, judge the evidence, and rewrite the query and
retry when the context is insufficient.

## How it works

1. **Ingest:** an uploaded PDF is parsed, split into chunks, embedded, and
   stored in Qdrant.
2. **Retrieve:** relevant chunks are fetched from Qdrant for the question.
3. **Rerank:** a cross-encoder reorders the chunks by relevance.
4. **Judge:** an LLM decides whether the context is sufficient.
5. **Rewrite or answer:** if the context is insufficient, the query is rewritten
   and retrieval retried (up to a maximum number of attempts). Otherwise the
   answer is generated with sources, or an "insufficient information" reply is
   returned.

## Tech Stack

- FastAPI + Uvicorn
- LangGraph / LangChain
- Qdrant Cloud (vector store)
- NVIDIA API for embeddings (`nvidia/nemotron-3.5-embed-8b`)
- `cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking (runs locally on CPU)
- PyPDF, PyMuPDF and RapidOCR for PDF parsing

## API

| Method | Endpoint  | Description                                           |
| ------ | --------- | ----------------------------------------------------- |
| GET    | `/`       | Basic status message                                  |
| GET    | `/health` | Health check                                          |
| POST   | `/upload` | Upload a PDF (multipart field `file`, max 50 MB)      |
| POST   | `/ask`    | Ask a question: query params `question` and `filename` |

Example:

```bash
# Upload
curl -F "file=@document.pdf" http://127.0.0.1:8000/upload

# Ask (use the "filename" returned by /upload)
curl -X POST "http://127.0.0.1:8000/ask?question=What%20is%20this%20about%3F&filename=<filename>"
```

Interactive docs are available at `/docs`.

## Environment Variables

Copy `.env.example` to `.env` for local development.

| Variable                   | Description                                              |
| -------------------------- | -------------------------------------------------------- |
| `HUGGINGFACEHUB_API_TOKEN` | Hugging Face API token                                   |
| `NVIDIA_API_KEY`           | NVIDIA API key (embeddings)                              |
| `QDRANT_URL`               | Qdrant Cloud cluster URL                                 |
| `QDRANT_API_KEY`           | Qdrant Cloud API key                                     |
| `ALLOWED_ORIGINS`          | Comma-separated frontend origins allowed by CORS         |

`ALLOWED_ORIGINS` example: `http://localhost:5173,https://your-app.vercel.app`
(no trailing slashes).

## Run Locally

Run from the project root (the folder containing `backend/`), because the code
uses `backend.*` imports.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then fill in your keys
uvicorn backend.main:app --reload
```

The API runs at `http://127.0.0.1:8000`.

## Run with Docker

```bash
docker build -t rerag-backend .
docker run -p 7860:7860 --env-file .env rerag-backend
```

The API runs at `http://localhost:7860`.

## Deploy to Hugging Face Spaces

1. Create a new Space and choose **Docker** as the SDK.
2. Push this repo to the Space (or connect it from GitHub).
3. Under **Settings → Variables and secrets**, add `HUGGINGFACEHUB_API_TOKEN`,
   `NVIDIA_API_KEY`, `QDRANT_URL` and `QDRANT_API_KEY` as **Secrets**.
4. Add `ALLOWED_ORIGINS` set to your frontend URL, then restart the Space.

Your API will be available at `https://<username>-<space-name>.hf.space`.

## Project Structure

```
backend/
├── main.py        # FastAPI app: CORS, /upload, /ask
├── resource.py    # Qdrant client, vector store, reranker, settings
├── model/         # Embedding and generator LLM setup
├── graph/         # LangGraph state and workflow
├── nodes/         # ingest, retrieve, rerank, judge, rewrite, generate, ...
└── uploads/       # Uploaded PDFs (created at runtime, not tracked)
Dockerfile
requirements.txt
```

## Notes

- Uploaded PDFs are stored on the container's local disk, which is **ephemeral**
  on Hugging Face Spaces. After a restart, `/ask` returns 404 until the document
  is uploaded again. Vectors persist in Qdrant Cloud.
- Never commit `.env`. Use `.env.example` as the template.
# 🧠 Enterprise RAG Knowledge Assistant

> **Internal ChatGPT for your company data — 100% free, open-source stack**

Upload internal documents (PDF, DOCX, CSV, HTML), ask questions in natural language, and get **accurate, source-cited answers** — all running locally at zero cost.

---

## ✨ Features

| Feature | Details |
|---|---|
| **Multi-format ingestion** | PDF (PyMuPDF), DOCX, CSV, HTML |
| **Hybrid retrieval** | FAISS vector search + BM25 keyword fusion |
| **Source citations** | Every answer links back to document + page |
| **Query expansion** | Synonym-based + (optional) LLM rewriting |
| **Feedback loop** | 👍/👎 per answer stored for future retraining |
| **Caching** | Redis caches embeddings + LLM responses |
| **Role-based access** | admin / user scoped document visibility |
| **Evaluation suite** | Precision@k, Recall@k, Faithfulness scoring |
| **Zero cost** | Groq free tier · FAISS · all open-source |

---

## 🏗️ Architecture

```
Frontend (Streamlit)
        │
Backend (FastAPI)
        │
  ┌─────┼──────────┐
  │     │          │
Ingest  Retrieve   RAG
  │     │          │
FAISS  BM25    Groq LLM
  │              │
PostgreSQL     Redis
```

---

## 🚀 Quick Start (Docker — recommended)

### 1. Clone & configure

```bash
git clone <repo>
cd rag-system
cp .env.example .env
```

Edit `.env` and add your **free Groq API key**:
- Sign up at https://console.groq.com (free, no card required)
- Copy your key into `GROQ_API_KEY=your_key_here`

If you are starting the backend locally without Docker, also set:
- `DATABASE_URL` for PostgreSQL
- `REDIS_URL` if you need a custom Redis instance

When using Docker Compose, `DATABASE_URL` and `REDIS_URL` are supplied by the compose service.

### 2. Start everything

```bash
docker-compose up --build
```

| Service | URL |
|---|---|
| Frontend (Streamlit) | http://localhost:8501 |
| Backend API | http://localhost:8000 |
| API Docs (Swagger) | http://localhost:8000/docs |

---

## 💻 Local Development (without Docker)

### Backend

```bash
# From the repository root
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r backend/requirements.txt

# Start Postgres + Redis (via Docker)
docker-compose up postgres redis -d

# Run migrations (first time only)
python -c "
import asyncio
from backend.database import engine, Base
from backend.models.orm_models import *
asyncio.run(engine.begin().__aenter__().__aexit__ and None)
"

# Start backend
uvicorn backend.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
pip install -r requirements.txt
BACKEND_URL=http://localhost:8000 streamlit run app.py
```

---

## 📁 Project Structure

```
rag-system/
├── backend/
│   ├── main.py                  # FastAPI app + lifespan
│   ├── config.py                # Settings (pydantic-settings)
│   ├── database.py              # Async SQLAlchemy + Redis pools
│   ├── api/
│   │   ├── documents.py         # Upload / list / delete
│   │   ├── query.py             # Ask questions
│   │   ├── feedback.py          # 👍/👎 feedback
│   │   └── health.py            # Health check
│   ├── ingestion/
│   │   ├── extractor.py         # PDF/DOCX/CSV/HTML → text
│   │   ├── chunker.py           # Sliding-window chunking
│   │   └── pipeline.py          # Full ingest orchestrator
│   ├── retrieval/
│   │   ├── embedder.py          # Sentence-transformers
│   │   ├── vector_store.py      # FAISS wrapper
│   │   └── retriever.py         # Hybrid search + query expansion
│   ├── rag/
│   │   └── pipeline.py          # Prompt building + Groq LLM
│   └── models/
│       ├── orm_models.py        # SQLAlchemy ORM
│       └── schemas.py           # Pydantic request/response
├── frontend/
│   └── app.py                   # Full Streamlit UI
├── tests/
│   └── evaluation.py            # Precision/Recall/Faithfulness
├── docker/
│   └── init.sql                 # PostgreSQL schema
├── docker-compose.yml
├── .env.example
└── README.md
```

---

## 🔌 API Reference

### Upload a document
```bash
curl -X POST http://localhost:8000/api/v1/documents/upload \
  -F "file=@report.pdf" \
  -F "uploaded_by=alice"
```

### Ask a question
```bash
curl -X POST http://localhost:8000/api/v1/query/ \
  -H "Content-Type: application/json" \
  -d '{"query": "What was the Q3 revenue?", "top_k": 5}'
```

### Submit feedback
```bash
curl -X POST http://localhost:8000/api/v1/feedback/ \
  -H "Content-Type: application/json" \
  -d '{"query_id": "<id>", "feedback": 1}'
```

---

## 🧪 Run Evaluation

```bash
cd rag-system
python -m tests.evaluation
```

---

## ⚙️ Configuration

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | required | Free at console.groq.com |
| `GROQ_MODEL` | llama3-8b-8192 | Free tier model |
| `EMBEDDING_MODEL` | all-MiniLM-L6-v2 | Sentence transformer |
| `CHUNK_SIZE` | 400 | Tokens per chunk |
| `CHUNK_OVERLAP` | 80 | Overlap between chunks |
| `TOP_K` | 5 | Chunks to retrieve |
| `HYBRID_ALPHA` | 0.7 | Vector vs BM25 weight |
| `CACHE_TTL_SECONDS` | 3600 | Redis cache TTL |
| `DATABASE_URL` | required | PostgreSQL connection string |
| `REDIS_URL` | redis://localhost:6379/0 | Redis connection URL |

---

## 🆓 Free Tier Limits

- **Groq**: 30 req/min, 14,400 req/day on free tier (plenty for internal use)
- **FAISS**: Local, unlimited
- **PostgreSQL + Redis**: Self-hosted via Docker, unlimited

---

## 🔮 Upgrade Path

| Component | Free (current) | Production upgrade |
|---|---|---|
| Vector DB | FAISS (local) | Qdrant / Weaviate |
| LLM | Groq free tier | Groq Pro / Ollama (fully local) |
| Embeddings | MiniLM-L6 | bge-large-en |
| Deployment | Docker local | AWS ECS / Railway |
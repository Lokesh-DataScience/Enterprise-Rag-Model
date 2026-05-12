"""
FastAPI application — wires everything together.

Startup:
  - Load embedding model (once, shared)
  - Load/create FAISS index (once, shared)
  - Create Redis connection pool

Routes are split into separate router files under api/.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from config import get_settings
from database import close_redis, get_redis
from retrieval.embedder import Embedder
from retrieval.vector_store import VectorStore
from retrieval.retriever import RetrievalEngine
from ingestion.pipeline import IngestionPipeline
from rag.pipeline import RAGPipeline

settings = get_settings()

# ── App-level singletons (shared across requests) ───────────────────
class AppState:
    embedder: Embedder
    vector_store: VectorStore
    retrieval_engine: RetrievalEngine
    ingestion_pipeline: IngestionPipeline
    rag_pipeline: RAGPipeline


app_state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown logic."""
    logger.info("🚀 Starting RAG Knowledge Assistant...")

    # ── Create DB tables if they don't exist ───────────────────
    logger.info("Creating database tables...")
    from database import engine, Base
    import models.orm_models  # noqa: F401 — ensure models are registered
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables ready")

    redis = await get_redis()

    logger.info("Loading embedding model...")
    app_state.embedder = Embedder(redis=redis)

    logger.info("Initialising vector store...")
    app_state.vector_store = VectorStore(dimension=settings.embedding_dimension)

    app_state.retrieval_engine = RetrievalEngine(
        embedder=app_state.embedder,
        vector_store=app_state.vector_store,
    )

    app_state.ingestion_pipeline = IngestionPipeline(
        embedder=app_state.embedder,
        vector_store=app_state.vector_store,
    )

    app_state.rag_pipeline = RAGPipeline(redis=redis)

    logger.success("✅ All systems ready")
    yield

    # Teardown
    logger.info("Shutting down...")
    await close_redis()


# ── FastAPI app ─────────────────────────────────────────────────────
app = FastAPI(
    title="Enterprise RAG Knowledge Assistant",
    description="Upload documents, ask questions, get cited answers.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],    # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Import and mount routers ─────────────────────────────────────────
from api.documents import router as docs_router
from api.query import router as query_router
from api.health import router as health_router
from api.feedback import router as feedback_router

app.include_router(docs_router, prefix="/api/v1/documents", tags=["Documents"])
app.include_router(query_router, prefix="/api/v1/query", tags=["Query"])
app.include_router(health_router, prefix="", tags=["Health"])
app.include_router(feedback_router, prefix="/api/v1/feedback", tags=["Feedback"])


@app.get("/")
async def root():
    return {
        "name": "Enterprise RAG Knowledge Assistant",
        "version": "1.0.0",
        "docs": "/docs",
    }
"""
Health check endpoint — used by Docker healthcheck and monitoring.
"""

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text

from database import get_db, get_redis
from models.orm_models import Document, Chunk
from models.schemas import HealthResponse
from main import app_state
from sqlalchemy import select, func

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health(db: AsyncSession = Depends(get_db)):
    # Postgres
    try:
        await db.execute(text("SELECT 1"))
        postgres_status = "ok"
    except Exception as e:
        postgres_status = f"error: {e}"

    # Redis
    try:
        redis = await get_redis()
        await redis.ping()
        redis_status = "ok"
    except Exception as e:
        redis_status = f"error: {e}"

    # Vector store
    try:
        total_vecs = app_state.vector_store.total_vectors
        vs_status = f"ok ({total_vecs} vectors)"
    except Exception as e:
        vs_status = f"error: {e}"

    # Counts
    doc_count = (await db.execute(select(func.count()).select_from(Document))).scalar() or 0
    chunk_count = (await db.execute(select(func.count()).select_from(Chunk))).scalar() or 0

    return HealthResponse(
        status="healthy" if postgres_status == "ok" else "degraded",
        postgres=postgres_status,
        redis=redis_status,
        vector_store=vs_status,
        total_documents=doc_count,
        total_chunks=chunk_count,
    )
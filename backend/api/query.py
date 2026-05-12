"""
Query endpoint:
  POST /api/v1/query    — ask a question, get a cited answer
"""

import time
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from database import get_db
from models.orm_models import QueryLog
from models.schemas import QueryRequest, QueryResponse
from main import app_state

router = APIRouter()


@router.post("/", response_model=QueryResponse)
async def query(
    req: QueryRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Main RAG query endpoint.
    1. Retrieve relevant chunks (hybrid vector + BM25)
    2. Generate answer via Groq LLM
    3. Return answer + source citations
    """
    t0 = time.time()

    # ── Retrieve ─────────────────────────────────────────────
    chunks, expanded_query = await app_state.retrieval_engine.retrieve(
        db=db,
        query=req.query,
        top_k=req.top_k,
        doc_ids=req.doc_ids,
        role=req.role or "user",
    )

    # ── Generate ──────────────────────────────────────────────
    answer, was_cached = await app_state.rag_pipeline.generate(
        query=req.query,
        expanded_query=expanded_query,
        chunks=chunks,
    )

    latency_ms = int((time.time() - t0) * 1000)
    sources = app_state.retrieval_engine.to_source_refs(chunks)

    # ── Log to DB ─────────────────────────────────────────────
    query_id = str(uuid.uuid4())
    log = QueryLog(
        id=uuid.UUID(query_id),
        session_id=req.session_id,
        query=req.query,
        expanded_query=expanded_query,
        answer=answer,
        sources=[s.model_dump() for s in sources],
        latency_ms=latency_ms,
        model_used=f"groq/{app_state.rag_pipeline.__class__.__name__}",
    )
    db.add(log)
    await db.commit()

    logger.info(
        f"Query answered in {latency_ms}ms "
        f"({'cached' if was_cached else 'generated'}) "
        f"| {len(sources)} sources"
    )

    return QueryResponse(
        answer=answer,
        sources=sources,
        query_id=query_id,
        expanded_query=expanded_query if expanded_query != req.query else None,
        latency_ms=latency_ms,
        model_used=f"groq/{app_state.rag_pipeline.__class__.__name__}",
        cached=was_cached,
    )
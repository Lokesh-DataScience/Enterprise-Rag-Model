"""
Retrieval Engine — the most critical component for answer quality.

Implements:
  1. Query expansion (synonyms / paraphrase)
  2. Hybrid search (FAISS vector + BM25 keyword)
  3. Score fusion (Reciprocal Rank Fusion)
  4. Metadata filtering (doc_ids, role access)
"""

from __future__ import annotations
import re
import uuid
from dataclasses import dataclass
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, text
from loguru import logger

from config import get_settings
from models.orm_models import Chunk, Document
from models.schemas import SourceRef
from retrieval.embedder import Embedder
from retrieval.vector_store import VectorStore

settings = get_settings()


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    filename: str
    content: str
    page_number: Optional[int]
    row_number: Optional[int]
    faiss_id: int
    vector_score: float
    bm25_score: float
    combined_score: float


class RetrievalEngine:
    def __init__(self, embedder: Embedder, vector_store: VectorStore):
        self.embedder = embedder
        self.vector_store = vector_store

    # ── Main entry point ────────────────────────────────────────────
    async def retrieve(
        self,
        db: AsyncSession,
        query: str,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
        role: str = "user",
    ) -> tuple[list[RetrievedChunk], str]:
        """
        Returns (chunks, expanded_query).
        """
        top_k = top_k or settings.top_k

        # ── Step 1: Query expansion ──────────────────────────────
        expanded = _expand_query(query)
        logger.debug(f"Query expanded: {query!r} → {expanded!r}")

        # ── Step 2: Vector search ────────────────────────────────
        query_vec, _ = await self.embedder.encode_single_cached(expanded)
        raw_results = self.vector_store.search(query_vec, top_k=top_k * 3)

        if not raw_results:
            return [], expanded

        # ── Step 3: Load chunks from DB ──────────────────────────
        faiss_ids = [r[0] for r in raw_results]
        vector_scores = {r[0]: r[1] for r in raw_results}

        chunk_rows = await self._load_chunks(db, faiss_ids, doc_ids, role)
        if not chunk_rows:
            return [], expanded

        # ── Step 4: BM25 re-rank ─────────────────────────────────
        corpus = [c.content for c in chunk_rows]
        bm25_scores = _bm25_score(expanded, corpus)

        # ── Step 5: Hybrid fusion (RRF) ───────────────────────────
        results = []
        for i, chunk in enumerate(chunk_rows):
            v_score = vector_scores.get(chunk.faiss_id, 0.0)
            b_score = bm25_scores[i]
            # Reciprocal Rank Fusion
            combined = (
                settings.hybrid_alpha * v_score
                + (1 - settings.hybrid_alpha) * (b_score / (1 + b_score))
            )
            results.append(
                RetrievedChunk(
                    chunk_id=str(chunk.id),
                    doc_id=str(chunk.doc_id),
                    filename=chunk.document.filename,
                    content=chunk.content,
                    page_number=chunk.page_number,
                    row_number=chunk.row_number,
                    faiss_id=chunk.faiss_id,
                    vector_score=v_score,
                    bm25_score=b_score,
                    combined_score=combined,
                )
            )

        results.sort(key=lambda x: x.combined_score, reverse=True)
        top_results = results[:top_k]

        logger.info(
            f"Retrieved {len(top_results)} chunks for query {query!r} "
            f"(vector={len(raw_results)}, after BM25 fusion)"
        )
        return top_results, expanded

    # ── DB helpers ───────────────────────────────────────────────────
    async def _load_chunks(
        self,
        db: AsyncSession,
        faiss_ids: list[int],
        doc_ids: list[str] | None,
        role: str,
    ) -> list[Chunk]:
        from sqlalchemy.orm import selectinload

        stmt = (
            select(Chunk)
            .options(selectinload(Chunk.document))
            .where(Chunk.faiss_id.in_(faiss_ids))
            .where(Document.status == "ready")
        )

        if doc_ids:
            uuids = [uuid.UUID(d) for d in doc_ids]
            stmt = stmt.where(Chunk.doc_id.in_(uuids))

        if role != "admin":
            stmt = stmt.join(Document).where(
                Document.role_access.in_(["user", "public"])
            )

        result = await db.execute(stmt)
        return list(result.scalars().all())

    def to_source_refs(
        self, chunks: list[RetrievedChunk]
    ) -> list[SourceRef]:
        return [
            SourceRef(
                doc_id=c.doc_id,
                filename=c.filename,
                page_number=c.page_number,
                row_number=c.row_number,
                chunk_id=c.chunk_id,
                relevance_score=round(c.combined_score, 4),
                snippet=c.content[:200],
            )
            for c in chunks
        ]


# ── Query expansion ─────────────────────────────────────────────────
_SYNONYMS: dict[str, list[str]] = {
    "sales": ["revenue", "income", "turnover"],
    "drop": ["decline", "decrease", "fall", "reduction"],
    "increase": ["growth", "rise", "improvement", "gain"],
    "cost": ["expense", "expenditure", "spending"],
    "profit": ["earnings", "margin", "net income"],
    "employee": ["staff", "worker", "personnel", "team member"],
    "customer": ["client", "buyer", "user"],
    "issue": ["problem", "bug", "error", "defect"],
}


def _expand_query(query: str) -> str:
    """
    Simple synonym-based query expansion.
    In production, replace with an LLM rewriter.
    """
    words = query.lower().split()
    extras: list[str] = []
    for word in words:
        clean = re.sub(r"[^\w]", "", word)
        if clean in _SYNONYMS:
            extras.extend(_SYNONYMS[clean][:2])

    if extras:
        return query + " " + " ".join(set(extras))
    return query


# ── BM25 ────────────────────────────────────────────────────────────
def _bm25_score(query: str, corpus: list[str]) -> list[float]:
    tokenized_corpus = [doc.lower().split() for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(query.lower().split())
    return list(scores.astype(float))
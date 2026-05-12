"""
Pydantic v2 schemas for API request/response validation.
"""

from __future__ import annotations
from typing import Optional, List
from uuid import UUID
from datetime import datetime
from pydantic import BaseModel, Field


# ── Document schemas ───────────────────────────────────────────────
class DocumentOut(BaseModel):
    id: UUID
    filename: str
    file_type: str
    file_size: Optional[int]
    total_pages: Optional[int]
    total_chunks: int
    status: str
    uploaded_by: str
    created_at: Optional[datetime]

    model_config = {"from_attributes": True}


class DocumentList(BaseModel):
    documents: List[DocumentOut]
    total: int


# ── Query schemas ──────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000)
    session_id: Optional[str] = None
    top_k: Optional[int] = Field(5, ge=1, le=20)
    doc_ids: Optional[List[str]] = None   # filter to specific docs
    role: Optional[str] = "user"


class SourceRef(BaseModel):
    doc_id: str
    filename: str
    page_number: Optional[int]
    row_number: Optional[int]
    chunk_id: str
    relevance_score: float
    snippet: str   # first 200 chars of chunk


class QueryResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    answer: str
    sources: List[SourceRef]
    query_id: str
    expanded_query: Optional[str]
    latency_ms: int
    model_used: str
    cached: bool = False


# ── Feedback schemas ───────────────────────────────────────────────
class FeedbackRequest(BaseModel):
    query_id: str
    feedback: int = Field(..., ge=-1, le=1)   # 1 | -1
    note: Optional[str] = None


# ── Health schema ──────────────────────────────────────────────────
class HealthResponse(BaseModel):
    status: str
    postgres: str
    redis: str
    vector_store: str
    total_documents: int
    total_chunks: int
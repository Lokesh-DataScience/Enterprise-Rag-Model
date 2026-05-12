"""
SQLAlchemy ORM models — mirrors the schema in docker/init.sql.
"""

import uuid
from datetime import datetime
from sqlalchemy import (
    Column, String, Integer, BigInteger, Text,
    DateTime, ForeignKey, SmallInteger, JSON
)
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import relationship
from database import Base


class Document(Base):
    __tablename__ = "documents"

    id           = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    filename     = Column(Text, nullable=False)
    file_type    = Column(String(10), nullable=False)
    file_size    = Column(BigInteger)
    total_pages  = Column(Integer)
    total_chunks = Column(Integer, default=0)
    status       = Column(String(20), default="pending")   # pending|processing|ready|failed
    error_msg    = Column(Text)
    uploaded_by  = Column(Text, default="anonymous")
    role_access  = Column(String(20), default="user")      # admin|user
    created_at   = Column(DateTime, default=datetime.utcnow)
    updated_at   = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    chunks = relationship("Chunk", back_populates="document", cascade="all, delete-orphan")

    def to_dict(self):
        return {
            "id": str(self.id),
            "filename": self.filename,
            "file_type": self.file_type,
            "file_size": self.file_size,
            "total_pages": self.total_pages,
            "total_chunks": self.total_chunks,
            "status": self.status,
            "uploaded_by": self.uploaded_by,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class Chunk(Base):
    __tablename__ = "chunks"

    id          = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    doc_id      = Column(UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"))
    chunk_index = Column(Integer, nullable=False)
    content     = Column(Text, nullable=False)
    page_number = Column(Integer)
    row_number  = Column(Integer)
    word_count  = Column(Integer)
    token_count = Column(Integer)
    faiss_id    = Column(BigInteger)   # position in FAISS index
    created_at  = Column(DateTime, default=datetime.utcnow)

    document = relationship("Document", back_populates="chunks")

    def to_dict(self):
        return {
            "id": str(self.id),
            "doc_id": str(self.doc_id),
            "chunk_index": self.chunk_index,
            "content": self.content,
            "page_number": self.page_number,
            "row_number": self.row_number,
            "faiss_id": self.faiss_id,
        }


class QueryLog(Base):
    __tablename__ = "query_logs"

    id             = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id     = Column(Text)
    query          = Column(Text, nullable=False)
    expanded_query = Column(Text)
    answer         = Column(Text)
    sources        = Column(JSONB)
    latency_ms     = Column(Integer)
    feedback       = Column(SmallInteger)   # 1 | -1 | NULL
    feedback_note  = Column(Text)
    model_used     = Column(Text)
    created_at     = Column(DateTime, default=datetime.utcnow)
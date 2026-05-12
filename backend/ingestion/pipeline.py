"""
Ingestion pipeline — orchestrates:
  extract → chunk → embed → store in FAISS + PostgreSQL

Designed to run as a background task after upload.
"""

from __future__ import annotations
import uuid
from pathlib import Path

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import update

from config import get_settings
from models.orm_models import Document, Chunk
from ingestion.extractor import extract_text
from ingestion.chunker import chunk_pages, TextChunk
from retrieval.embedder import Embedder
from retrieval.vector_store import VectorStore

settings = get_settings()


class IngestionPipeline:
    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
    ):
        self.embedder = embedder
        self.vector_store = vector_store

    async def ingest(
        self,
        db: AsyncSession,
        doc_id: str,
        file_bytes: bytes,
        filename: str,
        uploaded_by: str = "anonymous",
        role_access: str = "user",
    ) -> Document:
        """
        Full ingestion flow. Updates document status in DB throughout.
        """
        ext = Path(filename).suffix.lower()
        is_csv = ext == ".csv"

        # ── 1. Update status → processing ─────────────────────
        await self._set_status(db, doc_id, "processing")

        try:
            # ── 2. Extract text ─────────────────────────────────
            logger.info(f"[{doc_id}] Extracting text from {filename!r}")
            pages = extract_text(file_bytes, filename)
            if not pages:
                raise ValueError("No text could be extracted from document")

            # ── 3. Chunk ─────────────────────────────────────────
            logger.info(f"[{doc_id}] Chunking {len(pages)} pages")
            chunks: list[TextChunk] = chunk_pages(pages, is_csv=is_csv)

            # ── 4. Embed ─────────────────────────────────────────
            logger.info(f"[{doc_id}] Embedding {len(chunks)} chunks")
            texts = [c.content for c in chunks]
            embeddings = self.embedder.encode(texts)

            # ── 5. Store in FAISS ─────────────────────────────────
            logger.info(f"[{doc_id}] Storing in vector store")
            faiss_ids = self.vector_store.add(embeddings, doc_id)

            # ── 6. Store chunks in PostgreSQL ─────────────────────
            db_chunks = []
            for chunk, faiss_id in zip(chunks, faiss_ids):
                db_chunk = Chunk(
                    id=uuid.uuid4(),
                    doc_id=uuid.UUID(doc_id),
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    page_number=chunk.page_number,
                    row_number=chunk.row_number,
                    word_count=chunk.word_count,
                    token_count=chunk.token_count,
                    faiss_id=faiss_id,
                )
                db_chunks.append(db_chunk)

            db.add_all(db_chunks)

            # ── 7. Update document record ─────────────────────────
            total_pages = max((p[0] for p in pages), default=0)
            await db.execute(
                update(Document)
                .where(Document.id == uuid.UUID(doc_id))
                .values(
                    status="ready",
                    total_chunks=len(chunks),
                    total_pages=total_pages,
                    error_msg=None,
                )
            )
            await db.commit()

            logger.success(
                f"[{doc_id}] Ingestion complete: "
                f"{len(chunks)} chunks, {total_pages} pages"
            )

            return await db.get(Document, uuid.UUID(doc_id))

        except Exception as exc:
            logger.error(f"[{doc_id}] Ingestion failed: {exc}")
            await self._set_status(db, doc_id, "failed", str(exc))
            await db.commit()
            raise

    async def _set_status(
        self,
        db: AsyncSession,
        doc_id: str,
        status: str,
        error_msg: str | None = None,
    ):
        await db.execute(
            update(Document)
            .where(Document.id == uuid.UUID(doc_id))
            .values(status=status, error_msg=error_msg)
        )
        await db.commit()
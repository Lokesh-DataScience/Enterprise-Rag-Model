"""
Document management endpoints:
  POST /upload          — upload + ingest a document
  GET  /                — list all documents
  GET  /{doc_id}        — get single document
  DELETE /{doc_id}      — delete document + chunks + vectors
"""

import uuid
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, BackgroundTasks, Form
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from loguru import logger

from database import get_db
from config import get_settings
from models.orm_models import Document
from models.schemas import DocumentOut, DocumentList
from main import app_state

settings = get_settings()
router = APIRouter()

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".csv", ".html", ".htm"}


@router.post("/upload", response_model=DocumentOut, status_code=202)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    uploaded_by: str = Form(default="anonymous"),
    role_access: str = Form(default="user"),
    db: AsyncSession = Depends(get_db),
):
    """
    Upload a document for ingestion.
    Returns immediately with status=pending; ingestion runs in background.
    """
    # ── Validate ──────────────────────────────────────────────
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            400,
            f"Unsupported file type: {ext}. "
            f"Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > settings.max_file_size_mb:
        raise HTTPException(
            413, f"File too large: {size_mb:.1f}MB (max {settings.max_file_size_mb}MB)"
        )

    # ── Save file to disk ─────────────────────────────────────
    doc_id = str(uuid.uuid4())
    save_path = Path(settings.data_path) / doc_id
    save_path.mkdir(parents=True, exist_ok=True)
    (save_path / file.filename).write_bytes(content)

    # ── Create DB record ──────────────────────────────────────
    db_doc = Document(
        id=uuid.UUID(doc_id),
        filename=file.filename,
        file_type=ext.lstrip("."),
        file_size=len(content),
        status="pending",
        uploaded_by=uploaded_by,
        role_access=role_access,
    )
    db.add(db_doc)
    await db.commit()
    await db.refresh(db_doc)

    # ── Queue background ingestion ────────────────────────────
    background_tasks.add_task(
        _run_ingestion, doc_id, content, file.filename
    )

    logger.info(f"Document {doc_id} queued for ingestion: {file.filename!r}")
    return db_doc


async def _run_ingestion(doc_id: str, content: bytes, filename: str):
    """Background task — runs ingestion pipeline."""
    from database import AsyncSessionFactory
    async with AsyncSessionFactory() as db:
        try:
            await app_state.ingestion_pipeline.ingest(
                db=db,
                doc_id=doc_id,
                file_bytes=content,
                filename=filename,
            )
        except Exception as exc:
            logger.error(f"Background ingestion failed for {doc_id}: {exc}")


@router.get("/", response_model=DocumentList)
async def list_documents(
    db: AsyncSession = Depends(get_db),
    skip: int = 0,
    limit: int = 50,
):
    count_result = await db.execute(select(func.count()).select_from(Document))
    total = count_result.scalar()

    result = await db.execute(
        select(Document).order_by(Document.created_at.desc()).offset(skip).limit(limit)
    )
    docs = result.scalars().all()
    return DocumentList(documents=[d.to_dict() for d in docs], total=total)  # type: ignore[arg-type]


@router.get("/{doc_id}", response_model=DocumentOut)
async def get_document(doc_id: str, db: AsyncSession = Depends(get_db)):
    doc = await db.get(Document, uuid.UUID(doc_id))
    if not doc:
        raise HTTPException(404, "Document not found")
    return doc


@router.delete("/{doc_id}", status_code=204)
async def delete_document(doc_id: str, db: AsyncSession = Depends(get_db)):
    doc = await db.get(Document, uuid.UUID(doc_id))
    if not doc:
        raise HTTPException(404, "Document not found")

    # Remove from vector store
    removed = app_state.vector_store.delete_by_doc(doc_id)
    logger.info(f"Removed {removed} vectors for doc {doc_id}")

    # Cascade deletes chunks automatically (FK ON DELETE CASCADE)
    await db.delete(doc)
    await db.commit()

    # Clean up data directory
    import shutil
    data_dir = Path(settings.data_path) / doc_id
    if data_dir.exists():
        shutil.rmtree(data_dir)
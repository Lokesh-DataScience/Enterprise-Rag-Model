"""
Feedback endpoint — records user thumbs up/down on answers.
Powers the continuous improvement feedback loop.
"""

import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import update

from database import get_db
from models.orm_models import QueryLog
from models.schemas import FeedbackRequest

router = APIRouter()


@router.post("/")
async def submit_feedback(
    req: FeedbackRequest,
    db: AsyncSession = Depends(get_db),
):
    """Record feedback (1 = helpful, -1 = not helpful) on a query response."""
    result = await db.execute(
        update(QueryLog)
        .where(QueryLog.id == uuid.UUID(req.query_id))
        .values(feedback=req.feedback, feedback_note=req.note)
    )
    if result.rowcount == 0:
        raise HTTPException(404, "Query not found")
    await db.commit()
    return {"status": "recorded", "query_id": req.query_id}


@router.get("/stats")
async def feedback_stats(db: AsyncSession = Depends(get_db)):
    """Aggregated feedback stats for admin dashboard."""
    from sqlalchemy import select, func
    result = await db.execute(
        select(
            QueryLog.feedback,
            func.count(QueryLog.id).label("count"),
        )
        .where(QueryLog.feedback.isnot(None))
        .group_by(QueryLog.feedback)
    )
    rows = result.all()
    stats = {str(r.feedback): r.count for r in rows}
    thumbs_up = stats.get("1", 0)
    thumbs_down = stats.get("-1", 0)
    total = thumbs_up + thumbs_down
    return {
        "thumbs_up": thumbs_up,
        "thumbs_down": thumbs_down,
        "total_rated": total,
        "satisfaction_rate": round(thumbs_up / total * 100, 1) if total else 0,
    }
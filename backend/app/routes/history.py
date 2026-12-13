"""Prediction history retrieval and management endpoints."""

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session
from sqlalchemy import desc

from backend.app.database import get_db
from backend.app.models import PredictionRecord
from backend.app.schemas import HistoryItem

router = APIRouter(prefix="", tags=["History"])


@router.get("/history", response_model=List[HistoryItem])
def get_prediction_history(
    limit: int = Query(25, ge=1, le=100),
    offset: int = Query(0, ge=0),
    class_filter: Optional[str] = Query(None, description="Filter by predicted class"),
    db: Session = Depends(get_db),
):
    """
    Retrieve stored prediction records with pagination and optional class filtering.
    """
    query = db.query(PredictionRecord)
    if class_filter and isinstance(class_filter, str):
        query = query.filter(PredictionRecord.predicted_class == class_filter)

    records = query.order_by(desc(PredictionRecord.created_at)).offset(offset).limit(limit).all()
    return records


@router.get("/history/{record_id}", response_model=HistoryItem)
def get_single_prediction(record_id: int, db: Session = Depends(get_db)):
    """Retrieve detailed metadata for a specific prediction."""
    record = db.query(PredictionRecord).filter(PredictionRecord.id == record_id).first()
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction record with ID {record_id} does not exist.",
        )
    return record


@router.delete("/history/{record_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_prediction(record_id: int, db: Session = Depends(get_db)):
    """Delete a prediction record from history."""
    record = db.query(PredictionRecord).filter(PredictionRecord.id == record_id).first()
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction record with ID {record_id} does not exist.",
        )
    db.delete(record)
    db.commit()
    return None

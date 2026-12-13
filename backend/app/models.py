"""Database ORM models for tracking prediction history."""

from datetime import datetime, timezone
from sqlalchemy import Column, Integer, String, Float, DateTime, Text, JSON
from .database import Base


class PredictionRecord(Base):
    """
    Stores prediction metadata, confidence scores, and Grad-CAM artifact references.
    """
    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), index=True)
    original_filename = Column(String(255), nullable=False)
    predicted_class = Column(String(50), nullable=False, index=True)
    confidence = Column(Float, nullable=False)
    model_type = Column(String(50), nullable=False)
    execution_time_ms = Column(Float, nullable=False)
    class_probabilities = Column(JSON, nullable=False)
    gradcam_image_url = Column(String(512), nullable=True)
    stored_image_path = Column(String(512), nullable=True)

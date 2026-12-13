"""Pydantic schemas for request validation and response serialization."""

from datetime import datetime
from typing import Dict, Optional, List
from pydantic import BaseModel, Field


class ProbabilityBreakdown(BaseModel):
    epidural: float
    intraparenchymal: float
    intraventricular: float
    normal: float
    subarachnoid: float
    subdural: float


class PredictionResponse(BaseModel):
    prediction_id: int
    predicted_class: str
    confidence: float
    class_probabilities: Dict[str, float]
    model_type: str
    execution_time_ms: float
    gradcam_url: Optional[str] = None
    created_at: datetime
    disclaimer: str = (
        "Academic Research Prototype: This prediction is for educational and investigative "
        "purposes only and does NOT constitute a certified clinical medical diagnosis."
    )


class HistoryItem(BaseModel):
    id: int
    created_at: datetime
    original_filename: str
    predicted_class: str
    confidence: float
    model_type: str
    execution_time_ms: float
    class_probabilities: Dict[str, float]
    gradcam_image_url: Optional[str] = None

    class Config:
        from_attributes = True


class SystemStatus(BaseModel):
    status: str
    model_loaded: bool
    model_type: Optional[str]
    device: str
    version: str
    num_classes: int
    classes: List[str]

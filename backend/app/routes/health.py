"""System health and status inspection endpoint."""

from fastapi import APIRouter, Request
from backend.app.config import settings
from backend.app.schemas import SystemStatus

router = APIRouter(prefix="", tags=["Health"])


@router.get("/health", response_model=SystemStatus)
def check_system_health():
    """
    Check API status, model initialization, and device metadata.
    """
    from backend.app.main import get_predictor
    predictor = get_predictor()
    model_loaded = predictor is not None

    model_type = predictor.metadata.get("model_type") if model_loaded else None
    classes = predictor.class_names if model_loaded else []
    device = str(predictor.device) if model_loaded else "uninitialized"

    return SystemStatus(
        status="healthy",
        model_loaded=model_loaded,
        model_type=model_type,
        device=device,
        version=settings.VERSION,
        num_classes=len(classes),
        classes=classes,
    )

"""Prediction API endpoint."""

import asyncio
import time
import uuid
from pathlib import Path
from PIL import Image
import io
from fastapi import APIRouter, UploadFile, File, Query, HTTPException, Depends, Request, status
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.database import get_db
from backend.app.models import PredictionRecord
from backend.app.schemas import PredictionResponse
from backend.app.storage import upload_to_cloudinary

router = APIRouter(prefix="", tags=["Prediction"])


@router.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
def predict_brain_ct(
    request: Request,
    file: UploadFile = File(..., description="Brain CT scan slice (PNG, JPG)"),
    generate_gradcam: bool = Query(True, description="Whether to generate Grad-CAM visualization"),
    db: Session = Depends(get_db),
):
    """
    Upload a Brain CT slice and receive hemorrhage classification scores with optional Grad-CAM visualization.
    """
    start_time = time.time()

    # 1. Retrieve singleton model predictor
    from backend.app.main import get_predictor
    predictor = get_predictor()
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not yet initialized or loaded.",
        )

    # 2. Validate file extension
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{file_ext}'. Allowed formats: {', '.join(settings.ALLOWED_EXTENSIONS)}",
        )

    # 3. Read and validate file contents
    try:
        if hasattr(file, "file") and hasattr(file.file, "read"):
            contents = file.file.read()
        elif hasattr(file, "read"):
            contents = file.read()
        else:
            raise ValueError("File object does not have read method.")
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded file: {str(e)}",
        )

    if len(contents) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes).",
        )

    if len(contents) > settings.MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File size exceeds maximum limit of {settings.MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB.",
        )

    # 4. Verify raster readability with PIL
    try:
        with Image.open(io.BytesIO(contents)) as img:
            img.verify()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded file is not a valid or readable image: {str(e)}",
        )

    # 5. Generate unique IDs for artifact persistence
    scan_id = uuid.uuid4().hex[:12]
    saved_upload_path = settings.UPLOAD_DIR / f"{scan_id}_{file.filename}"
    with open(saved_upload_path, "wb") as f:
        f.write(contents)

    gradcam_filename = f"gradcam_{scan_id}.png"
    gradcam_output_path = settings.GRADCAM_DIR / gradcam_filename

    # 6. Execute model inference and Grad-CAM generation
    try:
        result = predictor.predict(
            image_input=contents,
            generate_gradcam=generate_gradcam,
            gradcam_output_path=str(gradcam_output_path) if generate_gradcam else None,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference pipeline execution error: {str(e)}",
        )

    elapsed_ms = round((time.time() - start_time) * 1000, 2)
    gradcam_url = f"/artifacts/visualizations/gradcam/{gradcam_filename}" if generate_gradcam else None
    stored_url = f"/artifacts/uploads/{scan_id}_{file.filename}"

    # Upload CT scan and Grad-CAM to Cloudinary when configured
    cloud_scan = upload_to_cloudinary(saved_upload_path, folder="intracranial-ct/uploads", public_id=f"scan_{scan_id}")
    if cloud_scan:
        stored_url = cloud_scan
    if generate_gradcam:
        cloud_cam = upload_to_cloudinary(gradcam_output_path, folder="intracranial-ct/gradcam", public_id=f"gradcam_{scan_id}")
        if cloud_cam:
            gradcam_url = cloud_cam

    # 7. Record in database history
    record = PredictionRecord(
        original_filename=file.filename,
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        model_type=result["model_type"],
        execution_time_ms=elapsed_ms,
        class_probabilities=result["class_probabilities"],
        gradcam_image_url=gradcam_url,
        stored_image_path=stored_url,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return PredictionResponse(
        prediction_id=record.id,
        predicted_class=record.predicted_class,
        confidence=record.confidence,
        class_probabilities=record.class_probabilities,
        model_type=record.model_type,
        execution_time_ms=record.execution_time_ms,
        gradcam_url=gradcam_url,
        created_at=record.created_at,
    )

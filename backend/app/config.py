"""Application configuration settings."""

import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv

load_dotenv()


class Settings:
    PROJECT_NAME: str = "Intracranial Hemorrhage Detection API"
    VERSION: str = "1.0.0"
    API_PREFIX: str = "/api"

    # Server settings
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))

    # Model checkpoint: checks for proposed_best.pth, then baseline_best.pth, then test_checkpoint.pth
    DEFAULT_CHECKPOINT = "artifacts/checkpoints/proposed_best.pth"
    FALLBACK_CHECKPOINT = "artifacts/checkpoints/test_checkpoint.pth"
    CHECKPOINT_PATH: str = os.getenv("CHECKPOINT_PATH", DEFAULT_CHECKPOINT)

    # Database: Supports PostgreSQL or SQLite fallback
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL", "sqlite:///./artifacts/prediction_history.db"
    )

    # Cloudinary object storage (optional; falls back to local /artifacts if unset)
    CLOUDINARY_CLOUD_NAME: str = os.getenv("CLOUDINARY_CLOUD_NAME", "")
    CLOUDINARY_API_KEY: str = os.getenv("CLOUDINARY_API_KEY", "")
    CLOUDINARY_API_SECRET: str = os.getenv("CLOUDINARY_API_SECRET", "")

    # Allowed CORS Origins (extendable via comma-separated CORS_ORIGINS env var)
    _extra_cors = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
    CORS_ORIGINS: List[str] = list(dict.fromkeys([
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8000",
        *_extra_cors,
    ]))

    # File uploads & Grad-CAM outputs
    MAX_UPLOAD_SIZE_BYTES: int = 10 * 1024 * 1024  # 10 MB
    ALLOWED_EXTENSIONS: set = {".png", ".jpg", ".jpeg"}
    UPLOAD_DIR: Path = Path("artifacts/uploads")
    VISUALIZATIONS_DIR: Path = Path("artifacts/visualizations")
    GRADCAM_DIR: Path = Path("artifacts/visualizations/gradcam")


settings = Settings()

# Ensure directories exist
settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
settings.VISUALIZATIONS_DIR.mkdir(parents=True, exist_ok=True)
settings.GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

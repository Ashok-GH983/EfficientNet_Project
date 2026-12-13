"""Cloudinary upload helper with graceful local fallback."""

from pathlib import Path
from typing import Optional
import cloudinary
import cloudinary.uploader

from backend.app.config import settings


def is_cloudinary_configured() -> bool:
    return bool(
        settings.CLOUDINARY_CLOUD_NAME
        and settings.CLOUDINARY_API_KEY
        and settings.CLOUDINARY_API_SECRET
    )


def _configure() -> None:
    cloudinary.config(
        cloud_name=settings.CLOUDINARY_CLOUD_NAME,
        api_key=settings.CLOUDINARY_API_KEY,
        api_secret=settings.CLOUDINARY_API_SECRET,
        secure=True,
    )


def upload_to_cloudinary(file_path: str | Path, folder: str, public_id: str) -> Optional[str]:
    """Upload a local image file to Cloudinary and return its HTTPS secure_url."""
    if not is_cloudinary_configured():
        return None
    p = Path(file_path)
    if not p.exists():
        return None
    _configure()
    res = cloudinary.uploader.upload(
        str(p),
        folder=folder,
        public_id=public_id,
        overwrite=True,
        resource_type="image",
    )
    return res.get("secure_url")

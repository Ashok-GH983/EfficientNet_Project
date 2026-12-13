"""FastAPI entrypoint and application setup."""

import os
import tempfile
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import backend.app  # Applies framework compatibility shim first

from pathlib import Path
from typing import Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.config import settings
from backend.app.database import engine, Base
from backend.app.routes import predict, history, health
from src.inference import HemorrhagePredictor

# Initialize DB tables
Base.metadata.create_all(bind=engine)

# Singleton predictor instance
_global_predictor: Optional[HemorrhagePredictor] = None


def get_predictor() -> Optional[HemorrhagePredictor]:
    """Retrieve singleton model predictor (loaded once and cached)."""
    global _global_predictor
    if _global_predictor is None:
        chk_path = Path(settings.CHECKPOINT_PATH)
        if not chk_path.exists():
            fallback = Path(settings.FALLBACK_CHECKPOINT)
            if fallback.exists():
                chk_path = fallback

        if chk_path.exists():
            try:
                import torch

                # ZeroGPU spaces emulate CUDA and fail if torch._C._cuda_init runs outside @spaces.GPU
                device = (
                    torch.device("cpu")
                    if os.getenv("SPACE_ID") or os.getenv("FORCE_CPU") == "1"
                    else None
                )
                print(f"[*] Initializing model predictor from: {chk_path.resolve()}...")
                _global_predictor = HemorrhagePredictor(
                    str(chk_path), device=device, enable_gradcam=True
                )
                print(f"[+] Model loaded successfully on device: {_global_predictor.device}")
            except Exception as e:
                print(f"[!] Failed to initialize model: {e}")
                _global_predictor = None
        else:
            print(f"[!] Warning: Checkpoint not found at '{chk_path}'. Model uninitialized.")
    return _global_predictor


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Academic Deep Learning Prototype for Intracranial Hemorrhage Classification and Grad-CAM Explainability.",
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static file serving for visualizations & uploads
app.mount(
    "/artifacts/visualizations",
    StaticFiles(directory=str(settings.VISUALIZATIONS_DIR)),
    name="visualizations",
)
app.mount(
    "/artifacts/uploads",
    StaticFiles(directory=str(settings.UPLOAD_DIR)),
    name="uploads",
)

# API Routers
app.include_router(predict.router, prefix=settings.API_PREFIX)
app.include_router(history.router, prefix=settings.API_PREFIX)
app.include_router(health.router, prefix=settings.API_PREFIX)


@app.get("/api/info")
def api_info():
    return {
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "status": "online",
        "docs_url": "/docs",
        "health_check": f"{settings.API_PREFIX}/health",
        "disclaimer": "Academic research prototype only. Not for clinical medical diagnosis.",
    }


# Static serving for built React frontend
frontend_dist = Path("frontend/dist")
if frontend_dist.exists() and (frontend_dist / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
else:
    @app.get("/")
    def root():
        return api_info()

"""Hugging Face Gradio Space entrypoint hosting the FastAPI inference backend."""

import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))

try:
    import spaces  # Must be imported before torch on ZeroGPU Spaces
except ImportError:
    spaces = None

import gradio as gr
import uvicorn
from backend.app.main import app


def _gpu_warmup() -> str:
    import torch

    return f"cuda_available={torch.cuda.is_available()}"


if spaces is not None:
    _gpu_warmup = spaces.GPU(_gpu_warmup)

with gr.Blocks(title="Intracranial CT Classifier API") as demo:
    gr.Markdown(
        "# Intracranial Hemorrhage Classification API\n"
        "FastAPI + EfficientNet-B3 + CBAM inference service is running.\n\n"
        "- Health check: `/api/health`\n"
        "- Swagger docs: `/docs`"
    )

app = gr.mount_gradio_app(app, demo, path="/gradio", ssr_mode=False)

if __name__ == "__main__":
    port = int(os.getenv("PORT") or os.getenv("GRADIO_SERVER_PORT") or "7860")
    uvicorn.run(app, host="0.0.0.0", port=port)

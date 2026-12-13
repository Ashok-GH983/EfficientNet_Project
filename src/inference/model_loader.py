"""Model loader for production inference."""

from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import torch
import torch.nn as nn
from src.models import build_model
from src.training.checkpoint import load_checkpoint


def load_inference_model(
    checkpoint_path: str,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Load trained model checkpoint and configure strictly for evaluation.
    Returns:
        model: evaluation-ready PyTorch model
        metadata: dictionary with class mappings, preprocessing configs, and version info
    """
    target_device = device or (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )

    chk = load_checkpoint(checkpoint_path, device=target_device)
    model_type = chk.get("model_type", "proposed")
    class_to_idx = chk["class_to_idx"]

    model = build_model(
        model_type=model_type,
        num_classes=len(class_to_idx),
        pretrained=False,
    )

    raw_state = chk["model_state_dict"]
    # Handle key naming differences between Colab and local modules
    cleaned_state = {}
    for k, v in raw_state.items():
        clean_k = k
        if "cbam.channel_attention." in clean_k:
            clean_k = clean_k.replace("cbam.channel_attention.", "cbam.ca.")
        if "cbam.spatial_attention." in clean_k:
            clean_k = clean_k.replace("cbam.spatial_attention.", "cbam.sa.")
        cleaned_state[clean_k] = v

    model.load_state_dict(cleaned_state, strict=True)
    model.to(target_device)
    model.eval()

    metadata = {
        "model_type": model_type,
        "class_to_idx": class_to_idx,
        "idx_to_class": chk.get("idx_to_class", {v: k for k, v in class_to_idx.items()}),
        "preprocessing_config": chk.get("preprocessing_config", {}),
        "best_metric": chk.get("best_metric", {}),
        "epoch": chk.get("epoch", -1),
    }

    return model, metadata

"""Self-contained checkpoint management for model weights and deployment metadata."""

from pathlib import Path
from typing import Dict, Any, Optional
import torch
import torch.nn as nn


CHECKPOINT_FORMAT_VERSION = "1.0.0"


def save_checkpoint(
    model: nn.Module,
    model_type: str,
    epoch: int,
    metric_name: str,
    metric_value: float,
    class_to_idx: Dict[str, int],
    preprocessing_config: Dict[str, Any],
    model_config: Dict[str, Any],
    training_config: Dict[str, Any],
    history: Dict[str, list],
    output_path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
) -> str:
    """
    Save complete, self-contained model checkpoint containing architecture, weights,
    preprocessing rules, class mappings, and training history.
    """
    save_path = Path(output_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Unwrap DataParallel/Distributed if wrapped
    raw_model = model.module if hasattr(model, "module") else model

    checkpoint = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_type": model_type,
        "epoch": epoch,
        "best_metric": {
            "name": metric_name,
            "value": float(metric_value),
        },
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "class_to_idx": class_to_idx,
        "idx_to_class": {v: k for k, v in class_to_idx.items()},
        "preprocessing_config": preprocessing_config,
        "model_config": model_config,
        "training_config": training_config,
        "history": history,
    }

    torch.save(checkpoint, save_path)
    print(f"[+] Successfully saved checkpoint to: {save_path.resolve()}")
    return str(save_path)


def load_checkpoint(
    checkpoint_path: str,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Load a saved model checkpoint and return metadata alongside state dict.
    Gracefully handles both full serialized metadata bundles and raw PyTorch state dicts.
    """
    chk_path = Path(checkpoint_path)
    if not chk_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {chk_path.resolve()}")

    map_location = device if device else torch.device("cpu")
    checkpoint = torch.load(chk_path, map_location=map_location, weights_only=False)

    default_classes = ["epidural", "intraparenchymal", "intraventricular", "normal", "subarachnoid", "subdural"]
    default_class_to_idx = {c: i for i, c in enumerate(default_classes)}

    # Case 1: Raw PyTorch state_dict (e.g. from Colab torch.save(model.state_dict()))
    if isinstance(checkpoint, dict) and "model_state_dict" not in checkpoint:
        is_proposed = any("cbam" in k for k in checkpoint.keys())
        return {
            "format_version": "raw_state_dict",
            "model_type": "proposed" if is_proposed else "baseline",
            "epoch": -1,
            "best_metric": {"name": "val_f1_macro", "value": 1.0},
            "model_state_dict": checkpoint,
            "class_to_idx": default_class_to_idx,
            "idx_to_class": {i: c for i, c in enumerate(default_classes)},
            "preprocessing_config": {
                "input_size": [300, 300],
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
        }

    # Case 2: Full metadata dictionary
    required_keys = {"model_state_dict", "model_type", "class_to_idx"}
    missing = required_keys - set(checkpoint.keys())
    if missing:
        raise ValueError(f"Corrupt or incompatible checkpoint missing keys: {missing}")

    return checkpoint

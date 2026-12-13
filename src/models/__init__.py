"""Models package initialization and factory function."""

from typing import Union, Dict, Any, Optional
import yaml
from .cbam import CBAM, ChannelAttention, SpatialAttention
from .baseline import BaselineEfficientNetB3
from .proposed_model import EfficientNetB3CBAM


def build_model(
    model_type: str = "proposed",
    num_classes: int = 6,
    pretrained: bool = True,
    dropout_rate: float = 0.3,
    config_path: Optional[str] = "configs/model.yaml",
) -> Union[BaselineEfficientNetB3, EfficientNetB3CBAM]:
    """
    Factory to construct Model A (Baseline) or Model B (Proposed CBAM).

    Args:
        model_type: 'baseline' (Model A) or 'proposed' (Model B)
        num_classes: number of output classes (6 for TBI-6000)
        pretrained: whether to initialize with ImageNet weights
        dropout_rate: classifier dropout rate
        config_path: path to model.yaml configuration
    """
    cbam_reduction = 16
    cbam_kernel = 7

    if config_path:
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)["model"]
                num_classes = cfg.get("num_classes", num_classes)
                dropout_rate = cfg.get("classifier_head", {}).get("dropout_rate", dropout_rate)
                cbam_reduction = cfg.get("cbam", {}).get("reduction_ratio", 16)
                cbam_kernel = cfg.get("cbam", {}).get("spatial_kernel_size", 7)
        except Exception:
            pass

    normalized_type = model_type.lower().strip()
    if normalized_type in ("baseline", "model_a", "efficientnet_b3"):
        return BaselineEfficientNetB3(
            num_classes=num_classes,
            pretrained=pretrained,
            dropout_rate=dropout_rate,
        )
    elif normalized_type in ("proposed", "model_b", "cbam", "efficientnet_b3_cbam"):
        return EfficientNetB3CBAM(
            num_classes=num_classes,
            pretrained=pretrained,
            dropout_rate=dropout_rate,
            cbam_reduction_ratio=cbam_reduction,
            cbam_spatial_kernel=cbam_kernel,
        )
    else:
        raise ValueError(f"Unknown model_type: '{model_type}'. Choose 'baseline' or 'proposed'.")


__all__ = [
    "CBAM",
    "ChannelAttention",
    "SpatialAttention",
    "BaselineEfficientNetB3",
    "EfficientNetB3CBAM",
    "build_model",
]

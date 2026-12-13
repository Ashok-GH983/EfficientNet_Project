"""Loss functions for Hemorrhage classification."""

import torch
import torch.nn as nn
from typing import Optional


def get_loss_criterion(
    loss_name: str = "cross_entropy",
    label_smoothing: float = 0.05,
    class_weights: Optional[torch.Tensor] = None,
) -> nn.Module:
    """
    Get classification loss criterion.
    Args:
        loss_name: 'cross_entropy'
        label_smoothing: label smoothing factor in [0.0, 1.0]
        class_weights: optional class weighting tensor of shape [num_classes]
    """
    name = loss_name.lower().strip()
    if name in ("cross_entropy", "ce"):
        return nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=label_smoothing,
        )
    else:
        raise ValueError(f"Unsupported loss function: {loss_name}")

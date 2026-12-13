"""Model A — Baseline EfficientNet-B3 Model for Hemorrhage Classification."""

from typing import Optional
import torch
import torch.nn as nn
from .efficientnet_b3 import build_efficientnet_backbone


class BaselineEfficientNetB3(nn.Module):
    """
    Model A: Pretrained EfficientNet-B3 + Adaptive Global Pooling + 6-class Head.
    """
    def __init__(
        self,
        num_classes: int = 6,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.features, self.out_channels = build_efficientnet_backbone(pretrained=pretrained)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate, inplace=True),
            nn.Linear(self.out_channels, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, 3, 300, 300] -> [B, 1536, 10, 10]
        x = self.features(x)
        # [B, 1536, 10, 10] -> [B, 1536, 1, 1]
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        # [B, 1536] -> [B, num_classes]
        logits = self.classifier(x)
        return logits

    def freeze_backbone(self) -> None:
        """Freeze feature extractor parameters for initial head warmup."""
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze all parameters for full fine-tuning."""
        for param in self.features.parameters():
            param.requires_grad = True

    def unfreeze_top_blocks(self, num_blocks: int = 3) -> None:
        """Unfreeze only top MBConv stages for stable fine-tuning."""
        # features has 9 children (0..8). Top blocks: 6, 7, 8
        total_children = len(list(self.features.children()))
        freeze_until = max(0, total_children - num_blocks)

        for i, child in enumerate(self.features.children()):
            requires_grad = i >= freeze_until
            for param in child.parameters():
                param.requires_grad = requires_grad

    def get_last_conv_layer(self) -> nn.Module:
        """Returns the final convolutional block for Grad-CAM target layer."""
        return self.features[-1]

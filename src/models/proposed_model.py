"""Model B — Proposed Model: EfficientNet-B3 + CBAM Attention Module."""

from typing import Optional, Dict
import torch
import torch.nn as nn
from .efficientnet_b3 import build_efficientnet_backbone
from .cbam import CBAM


class EfficientNetB3CBAM(nn.Module):
    """
    Model B: Pretrained EfficientNet-B3 + CBAM Attention + Global Pooling + 6-class Head.
    """
    def __init__(
        self,
        num_classes: int = 6,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
        cbam_reduction_ratio: int = 16,
        cbam_spatial_kernel: int = 7,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.features, self.out_channels = build_efficientnet_backbone(pretrained=pretrained)

        # CBAM Attention inserted right after feature extractor
        self.cbam = CBAM(
            in_channels=self.out_channels,
            reduction_ratio=cbam_reduction_ratio,
            spatial_kernel_size=cbam_spatial_kernel,
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate, inplace=True),
            nn.Linear(self.out_channels, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Feature extraction: [B, 3, 300, 300] -> [B, 1536, 10, 10]
        feats = self.features(x)
        # 2. CBAM dual attention refinement: [B, 1536, 10, 10] -> [B, 1536, 10, 10]
        refined = self.cbam(feats)
        # 3. Pooling: [B, 1536, 10, 10] -> [B, 1536, 1, 1]
        pooled = self.avgpool(refined)
        flat = torch.flatten(pooled, 1)
        # 4. Classification: [B, 1536] -> [B, num_classes]
        logits = self.classifier(flat)
        return logits

    def freeze_backbone(self) -> None:
        """Freeze feature extractor parameters; keep CBAM and Head trainable."""
        for param in self.features.parameters():
            param.requires_grad = False
        for param in self.cbam.parameters():
            param.requires_grad = True
        for param in self.classifier.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self) -> None:
        """Unfreeze all parameters for end-to-end fine-tuning."""
        for param in self.parameters():
            param.requires_grad = True

    def unfreeze_top_blocks(self, num_blocks: int = 3) -> None:
        """Unfreeze top stages of backbone alongside CBAM and head."""
        total_children = len(list(self.features.children()))
        freeze_until = max(0, total_children - num_blocks)

        for i, child in enumerate(self.features.children()):
            requires_grad = i >= freeze_until
            for param in child.parameters():
                param.requires_grad = requires_grad

        for param in self.cbam.parameters():
            param.requires_grad = True
        for param in self.classifier.parameters():
            param.requires_grad = True

    def get_last_conv_layer(self) -> nn.Module:
        """Returns the final convolutional block for Grad-CAM."""
        return self.features[-1]

    def get_cbam_module(self) -> nn.Module:
        """Returns the CBAM module."""
        return self.cbam

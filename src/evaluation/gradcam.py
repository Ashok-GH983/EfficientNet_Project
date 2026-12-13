"""Grad-CAM (Gradient-weighted Class Activation Mapping) for model interpretability.

Reference:
    Selvaraju, R. R. et al. (2017). Grad-CAM: Visual Explanations from
    Deep Networks via Gradient-Based Localization. ICCV 2017.
"""

import os
import tempfile
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

from pathlib import Path
from typing import Optional, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


class GradCAM:
    """
    Computes class activation heatmaps for convolutional neural networks.
    """
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None

        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate normalized Grad-CAM heatmap for an input tensor [1, C, H, W].
        Returns 2D numpy array [H, W] with values in [0.0, 1.0].
        """
        self.model.eval()
        self.model.zero_grad()

        # Forward pass
        logits = self.model(input_tensor)

        if target_class_idx is None:
            target_class_idx = int(torch.argmax(logits, dim=1).item())

        # Target score for backpropagation
        score = logits[0, target_class_idx]
        score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            raise RuntimeError("Gradients or activations not captured by Grad-CAM hooks.")

        # Global average pooling of gradients: [1, C, 1, 1]
        alpha = torch.mean(self.gradients, dim=(2, 3), keepdim=True)

        # Weighted combination of feature maps: [1, 1, H, W]
        cam = torch.sum(alpha * self.activations, dim=1, keepdim=True)
        # Apply ReLU to focus on positive contributions
        cam = F.relu(cam)

        # Upsample to match input tensor spatial resolution
        h, w = input_tensor.shape[2], input_tensor.shape[3]
        cam = F.interpolate(cam, size=(h, w), mode="bilinear", align_corners=False)

        cam_np = cam.squeeze().cpu().numpy()
        # Normalize into [0, 1]
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np

    def overlay_and_save(
        self,
        original_image_path: str,
        heatmap: np.ndarray,
        output_path: str,
        predicted_class: str,
        confidence: float,
        alpha: float = 0.4,
    ) -> str:
        """
        Overlay heatmap onto original CT slice and export comparison figure.
        """
        orig_img = Image.open(original_image_path).convert("RGB")
        orig_w, orig_h = orig_img.size

        # Resize heatmap to original image dimensions
        heatmap_img = Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
            (orig_w, orig_h), resample=Image.BILINEAR
        )
        heatmap_resized = np.array(heatmap_img) / 255.0

        # Apply colormap (Jet)
        cmap = plt.get_cmap("jet")
        colored_heatmap = cmap(heatmap_resized)[:, :, :3]  # Drop alpha

        orig_np = np.array(orig_img) / 255.0
        blended = (1 - alpha) * orig_np + alpha * colored_heatmap
        blended = np.clip(blended, 0.0, 1.0)

        # Plot comparison
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=300)
        axes[0].imshow(orig_img, cmap="gray")
        axes[0].set_title("Original CT Slice", fontsize=12)
        axes[0].axis("off")

        axes[1].imshow(heatmap_resized, cmap="jet")
        axes[1].set_title(f"Grad-CAM Heatmap", fontsize=12)
        axes[1].axis("off")

        axes[2].imshow(blended)
        axes[2].set_title(f"Overlay: {predicted_class} ({confidence * 100:.1f}%)", fontsize=12)
        axes[2].axis("off")

        fig.tight_layout()
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file, bbox_inches="tight")
        plt.close(fig)

        print(f"[+] Grad-CAM explanation saved to: {out_file.resolve()}")
        return str(out_file)

"""Inference engine for CT Brain Hemorrhage Prediction."""

import io
from pathlib import Path
from typing import Union, Dict, Any, Optional
from PIL import Image
import numpy as np
import torch
import torch.nn as nn

from src.data.preprocessing import get_transforms
from src.inference.model_loader import load_inference_model
from src.evaluation.gradcam import GradCAM


class HemorrhagePredictor:
    """
    Production-grade inference pipeline for single CT scan classification.
    """
    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[torch.device] = None,
        enable_gradcam: bool = True,
    ):
        self.device = device or (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        self.model, self.metadata = load_inference_model(checkpoint_path, device=self.device)
        self.class_to_idx = self.metadata["class_to_idx"]
        self.idx_to_class = self.metadata["idx_to_class"]
        self.class_names = [self.idx_to_class[i] for i in range(len(self.class_to_idx))]
        self.transform = get_transforms(split="inference")

        self.enable_gradcam = enable_gradcam
        self.gradcam = None
        if enable_gradcam:
            try:
                target_layer = self.model.get_last_conv_layer()
                self.gradcam = GradCAM(self.model, target_layer)
            except Exception as e:
                print(f"[!] Warning: Grad-CAM initialization failed ({e}); proceeding without Grad-CAM.")

    def _load_image(self, image_input: Union[str, Path, bytes, Image.Image]) -> Image.Image:
        """Standardize image input into PIL Image."""
        if isinstance(image_input, (str, Path)):
            p = Path(image_input)
            if not p.exists():
                raise FileNotFoundError(f"Image not found at: {p.resolve()}")
            return Image.open(p).copy()
        elif isinstance(image_input, bytes):
            return Image.open(io.BytesIO(image_input)).copy()
        elif isinstance(image_input, Image.Image):
            return image_input.copy()
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

    def predict(
        self,
        image_input: Union[str, Path, bytes, Image.Image],
        generate_gradcam: bool = False,
        gradcam_output_path: Optional[str] = None,
        use_tta: bool = True,
    ) -> Dict[str, Any]:
        """
        Run inference on a single CT scan image.

        Args:
            image_input: Input image path, bytes, or PIL Image.
            generate_gradcam: Whether to generate Grad-CAM visualization.
            gradcam_output_path: Output path for Grad-CAM overlay.
            use_tta: Test-Time Augmentation (averages original + mirrored slice) for higher stability.

        Returns:
            Dictionary containing predicted class, confidence, full probability distribution,
            and optional Grad-CAM visualization path.
        """
        pil_img = self._load_image(image_input)

        # Preprocessing: convert, resize, normalize -> [1, 3, H, W] (384x384 for V2)
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        # Forward pass (with TTA for extra accuracy)
        with torch.no_grad():
            logits = self.model(tensor)
            if use_tta:
                flip_img = pil_img.transpose(Image.FLIP_LEFT_RIGHT)
                flip_tensor = self.transform(flip_img).unsqueeze(0).to(self.device)
                logits = (logits + self.model(flip_tensor)) * 0.5
            probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_class = self.idx_to_class[pred_idx]
        confidence = float(probs[pred_idx])

        class_probabilities = {
            self.idx_to_class[i]: float(probs[i])
            for i in range(len(self.class_names))
        }

        result = {
            "predicted_class": pred_class,
            "confidence": confidence,
            "class_probabilities": class_probabilities,
            "model_type": self.metadata["model_type"],
            "disclaimer": (
                "Academic Research Prototype: This prediction is for educational and "
                "investigative purposes only and does NOT constitute clinical medical diagnosis."
            ),
        }

        # Grad-CAM heatmap generation if requested
        if generate_gradcam and self.gradcam is not None:
            tensor_for_cam = self.transform(pil_img).unsqueeze(0).to(self.device)
            heatmap = self.gradcam.generate_heatmap(tensor_for_cam, target_class_idx=pred_idx)

            if gradcam_output_path:
                # Save overlay visualization
                temp_dir = Path("artifacts/visualizations")
                temp_dir.mkdir(parents=True, exist_ok=True)
                temp_orig_path = temp_dir / "temp_ct_slice.png"
                pil_img.save(temp_orig_path)
                saved_path = self.gradcam.overlay_and_save(
                    original_image_path=str(temp_orig_path),
                    heatmap=heatmap,
                    output_path=gradcam_output_path,
                    predicted_class=pred_class,
                    confidence=confidence,
                )
                result["gradcam_visualization_path"] = saved_path

        return result

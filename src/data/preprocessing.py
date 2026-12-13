"""Image preprocessing and data augmentation transforms for EfficientNet-B3.

Handles:
1. Converting single-channel grayscale CT PNGs ('L') to 3-channel RGB.
2. Bilinear resizing to 300x300 (EfficientNet-B3 standard resolution).
3. Normalization with ImageNet mean & std.
4. Training-only data augmentations (flips, slight rotations, affine shifts).
5. Clean fallback to pure PIL/NumPy/torch when torchvision is not installed.
"""

from typing import Dict, Any, Optional, Callable
from PIL import Image
import numpy as np
import torch
import yaml

# Check torchvision availability
try:
    from torchvision import transforms
    HAS_TORCHVISION = True
except Exception:
    HAS_TORCHVISION = False


def load_dataset_config(config_path: str = "configs/dataset.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["dataset"]


def to_rgb_pil(img: Image.Image) -> Image.Image:
    """Ensure image is in 3-channel RGB mode."""
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


class FallbackTransform:
    """Pure PIL/PyTorch transform pipeline when torchvision is not present."""
    def __init__(
        self,
        image_size: tuple = (300, 300),
        is_training: bool = False,
        mean: list = [0.485, 0.456, 0.406],
        std: list = [0.229, 0.224, 0.225],
    ):
        self.image_size = tuple(image_size)
        self.is_training = is_training
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __call__(self, img: Image.Image) -> torch.Tensor:
        # 1. Convert to RGB
        img = to_rgb_pil(img)

        # 2. Training augmentation (if requested)
        if self.is_training:
            import random
            if random.random() > 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() > 0.5:
                angle = random.uniform(-15, 15)
                img = img.rotate(angle, resample=Image.BILINEAR)

        # 3. Resize to target dimension
        img = img.resize(self.image_size, resample=Image.BILINEAR)

        # 4. Convert to PyTorch Tensor [C, H, W] in range [0, 1]
        arr = np.array(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1)

        # 5. Normalize
        tensor = (tensor - self.mean) / self.std
        return tensor


def get_transforms(
    split: str = "train",
    config_path: str = "configs/dataset.yaml",
) -> Callable[[Image.Image], torch.Tensor]:
    """
    Get preprocessing transforms for a given split ('train', 'val', 'test', 'inference').
    """
    config = load_dataset_config(config_path)
    img_size = tuple(config.get("input_resolution", [300, 300]))
    norm = config.get("normalization", {})
    mean = norm.get("mean", [0.485, 0.456, 0.406])
    std = norm.get("std", [0.229, 0.224, 0.225])

    is_train = split == "train"

    if HAS_TORCHVISION:
        if is_train:
            return transforms.Compose([
                transforms.Lambda(to_rgb_pil),
                transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])
        else:
            return transforms.Compose([
                transforms.Lambda(to_rgb_pil),
                transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])
    else:
        return FallbackTransform(
            image_size=img_size,
            is_training=is_train,
            mean=mean,
            std=std,
        )

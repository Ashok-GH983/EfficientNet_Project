"""PyTorch Dataset implementation for Intracranial Hemorrhage detection."""

from pathlib import Path
from typing import Optional, Callable, Dict, Any, Tuple
from PIL import Image
import pandas as pd
import torch
from torch.utils.data import Dataset


class HemorrhageDataset(Dataset):
    """
    PyTorch Dataset for TBI-6000 Brain CT Hemorrhage Classification.
    """
    def __init__(
        self,
        manifest_csv_path: str,
        data_root_dir: str = "TBI-6000 data",
        transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
    ):
        self.csv_path = Path(manifest_csv_path)
        self.data_root = Path(data_root_dir)
        self.transform = transform

        if not self.csv_path.exists():
            raise FileNotFoundError(f"Manifest CSV not found: {self.csv_path}")

        self.df = pd.read_csv(self.csv_path)
        required_cols = {"filename", "class_name", "class_idx", "relative_path"}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"Manifest CSV is missing required columns: {missing}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict[str, Any]]:
        row = self.df.iloc[idx]
        img_rel_path = row["relative_path"]
        img_full_path = self.data_root / img_rel_path

        if not img_full_path.exists():
            raise FileNotFoundError(f"CT image file not found: {img_full_path}")

        try:
            with Image.open(img_full_path) as img:
                # Load image into memory
                img = img.copy()
        except Exception as e:
            raise IOError(f"Failed to read image at {img_full_path}: {e}")

        # Apply transformations
        if self.transform is not None:
            tensor = self.transform(img)
        else:
            import numpy as np
            arr = np.array(img, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr)

        label = int(row["class_idx"])
        metadata = {
            "filename": row["filename"],
            "class_name": row["class_name"],
            "base_id": row.get("base_id", ""),
            "is_augmented": bool(row.get("is_augmented", False)),
        }

        return tensor, label, metadata

"""Unit tests for dataset loading, preprocessing, and splitting."""

import unittest
from pathlib import Path
import torch
from src.data.dataset import HemorrhageDataset
from src.data.preprocessing import get_transforms
from src.data.splitting import extract_base_id


class TestDataPipeline(unittest.TestCase):
    def test_extract_base_id(self):
        self.assertEqual(
            extract_base_id("ID_100_epidural_UNIQUE_aug_4077.png"),
            "ID_100_epidural_UNIQUE"
        )
        self.assertEqual(
            extract_base_id("ID_100_epidural_UNIQUE.png"),
            "ID_100_epidural_UNIQUE"
        )
        self.assertEqual(
            extract_base_id("ID_315_subdural_UNIQUE.png"),
            "ID_315_subdural_UNIQUE"
        )

    def test_manifest_existence(self):
        self.assertTrue(Path("data/splits/train.csv").exists())
        self.assertTrue(Path("data/splits/val.csv").exists())
        self.assertTrue(Path("data/splits/test.csv").exists())
        self.assertTrue(Path("data/splits/split_manifest.json").exists())

    def test_dataset_item_shape(self):
        train_csv = "data/splits/train.csv"
        if not Path(train_csv).exists():
            self.skipTest("Manifest CSV not yet generated.")

        transform = get_transforms("val")
        ds = HemorrhageDataset(train_csv, "TBI-6000 data", transform=transform)
        self.assertGreater(len(ds), 0)

        tensor, label, meta = ds[0]
        self.assertEqual(tensor.shape, torch.Size([3, 300, 300]))
        self.assertIsInstance(label, int)
        self.assertIn("class_name", meta)


if __name__ == "__main__":
    unittest.main()

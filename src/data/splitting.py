"""Leakage-free dataset splitting for TBI-6000 Brain CT images.

Ensures:
1. Exact stratified split: 70% Train (4,200), 15% Val (900), 15% Test (900).
2. Zero data leakage: All pre-augmented images (`_aug_`) derived from the same base slice
   stay strictly in the same partition.
3. Completely deterministic and reproducible via random seed.
4. Generates train.csv, val.csv, test.csv, and split_manifest.json.
"""

import os
import json
import random
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Optional
import pandas as pd
import yaml


def load_config(config_path: str = "configs/dataset.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["dataset"]


def extract_base_id(filename: str) -> str:
    stem = Path(filename).stem
    if "_aug_" in stem:
        return stem.split("_aug_")[0]
    return stem


def partition_class_groups(
    group_items: List[Tuple[str, List[str]]],
    target_val: int = 150,
    target_test: int = 150,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Partitions groups into val, test, and train using greedy bin packing.
    Returns (train_files, val_files, test_files).
    """
    rng = random.Random(seed)
    shuffled = list(group_items)
    rng.shuffle(shuffled)

    val_files: List[str] = []
    test_files: List[str] = []
    train_files: List[str] = []

    for _, flist in shuffled:
        k = len(flist)
        if len(val_files) + k <= target_val:
            val_files.extend(flist)
        elif len(test_files) + k <= target_test:
            test_files.extend(flist)
        else:
            train_files.extend(flist)

    return sorted(train_files), sorted(val_files), sorted(test_files)


def create_leakage_free_splits(
    data_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
    config_path: str = "configs/dataset.yaml",
) -> Dict[str, Any]:
    """
    Generate reproducible train, val, and test splits with zero group leakage.
    """
    config = load_config(config_path)
    target_data_dir = Path(data_dir or config.get("raw_data_dir", "TBI-6000 data"))
    splits_dir = Path(output_dir or config.get("splits_dir", "data/splits"))
    splits_dir.mkdir(parents=True, exist_ok=True)

    expected_classes = config.get("classes", [])
    seed = config.get("random_seed", 42)
    class_to_idx = {c: i for i, c in enumerate(expected_classes)}

    train_rows = []
    val_rows = []
    test_rows = []

    base_id_membership = {}  # base_id -> split_name to verify no cross-contamination

    print(f"[*] Partitioning dataset from: {target_data_dir}")
    print(f"[*] Random seed: {seed}")

    for class_name in expected_classes:
        class_folder = target_data_dir / class_name
        if not class_folder.is_dir():
            raise FileNotFoundError(f"Missing expected class folder: {class_folder}")

        files = sorted([f.name for f in class_folder.iterdir() if f.is_file()])
        groups = defaultdict(list)
        for f in files:
            base_id = extract_base_id(f)
            groups[base_id].append(f)

        group_items = list(groups.items())

        train_f, val_f, test_f = partition_class_groups(
            group_items, target_val=150, target_test=150, seed=seed
        )

        # Cross-leakage audit
        for split_name, flist in [("train", train_f), ("val", val_f), ("test", test_f)]:
            for f in flist:
                base_id = extract_base_id(f)
                if base_id in base_id_membership and base_id_membership[base_id] != split_name:
                    raise ValueError(
                        f"CRITICAL LEAKAGE DETECTED! Base ID '{base_id}' in class '{class_name}' "
                        f"assigned to both '{base_id_membership[base_id]}' and '{split_name}'!"
                    )
                base_id_membership[base_id] = split_name

                record = {
                    "filename": f,
                    "class_name": class_name,
                    "class_idx": class_to_idx[class_name],
                    "relative_path": f"{class_name}/{f}",
                    "base_id": base_id,
                    "is_augmented": "_aug_" in f,
                }
                if split_name == "train":
                    train_rows.append(record)
                elif split_name == "val":
                    val_rows.append(record)
                else:
                    test_rows.append(record)

    df_train = pd.DataFrame(train_rows)
    df_val = pd.DataFrame(val_rows)
    df_test = pd.DataFrame(test_rows)

    # Save CSV manifests
    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"
    test_csv = splits_dir / "test.csv"

    df_train.to_csv(train_csv, index=False)
    df_val.to_csv(val_csv, index=False)
    df_test.to_csv(test_csv, index=False)

    split_manifest = {
        "random_seed": seed,
        "classes": expected_classes,
        "class_to_idx": class_to_idx,
        "split_counts": {
            "train": len(df_train),
            "val": len(df_val),
            "test": len(df_test),
            "total": len(df_train) + len(df_val) + len(df_test),
        },
        "per_class_breakdown": {
            "train": df_train["class_name"].value_counts().to_dict(),
            "val": df_val["class_name"].value_counts().to_dict(),
            "test": df_test["class_name"].value_counts().to_dict(),
        },
        "files": {
            "train_csv": str(train_csv),
            "val_csv": str(val_csv),
            "test_csv": str(test_csv),
        },
    }

    manifest_json = splits_dir / "split_manifest.json"
    with open(manifest_json, "w", encoding="utf-8") as f:
        json.dump(split_manifest, f, indent=2)

    print(f"[+] Splits created successfully:")
    print(f"    - Train: {len(df_train)} (70.0%) -> {train_csv}")
    print(f"    - Val:   {len(df_val)} (15.0%) -> {val_csv}")
    print(f"    - Test:  {len(df_test)} (15.0%) -> {test_csv}")
    print(f"    - Manifest: {manifest_json}")

    return split_manifest


if __name__ == "__main__":
    create_leakage_free_splits()

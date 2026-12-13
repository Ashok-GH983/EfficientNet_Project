"""CLI Entrypoint for Model Training (Local and Cloud).

Supports:
- Model A (Baseline: EfficientNet-B3)
- Model B (Proposed: EfficientNet-B3 + CBAM)
- Staged transfer learning
- Full checkpoint saving & metric tracking
"""

import argparse
import os
import yaml
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from src.data.dataset import HemorrhageDataset
from src.data.preprocessing import get_transforms
from src.models import build_model
from src.training.loss import get_loss_criterion
from src.training.trainer import HemorrhageTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train Intracranial Hemorrhage Classifier")
    parser.add_argument("--model-type", type=str, default="proposed", choices=["baseline", "proposed"],
                        help="Model architecture: 'baseline' (Model A) or 'proposed' (Model B)")
    parser.add_argument("--data-root", type=str, default="TBI-6000 data", help="Root directory of raw images")
    parser.add_argument("--splits-dir", type=str, default="data/splits", help="Directory containing split CSVs")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size")
    parser.add_argument("--lr", type=float, default=0.0003, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay")
    parser.add_argument("--pretrained", action="store_true", default=True, help="Use ImageNet pretrained weights")
    parser.add_argument("--no-pretrained", action="store_false", dest="pretrained")
    parser.add_argument("--freeze-epochs", type=int, default=3, help="Warmup epochs with frozen backbone")
    parser.add_argument("--device", type=str, default="", help="Device: 'cuda' or 'cpu'")
    parser.add_argument("--output-dir", type=str, default="artifacts/checkpoints", help="Directory to save checkpoints")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device) if args.device else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )

    print(f"\n{'='*70}")
    print(f"[*] Training Execution: {args.model_type.upper()}")
    print(f"    - Device: {device}")
    print(f"    - Pretrained weights: {args.pretrained}")
    print(f"    - Epochs: {args.epochs} (Warmup freeze: {args.freeze_epochs})")
    print(f"    - Batch Size: {args.batch_size} | LR: {args.lr}")
    print(f"{'='*70}\n")

    # Load Dataset Splits
    splits_path = Path(args.splits_dir)
    train_csv = splits_path / "train.csv"
    val_csv = splits_path / "val.csv"

    if not train_csv.exists() or not val_csv.exists():
        raise FileNotFoundError(
            f"Splits not found in '{splits_path}'. Run 'python -m src.data.splitting' first."
        )

    # Transforms & Datasets
    train_ds = HemorrhageDataset(
        manifest_csv_path=str(train_csv),
        data_root_dir=args.data_root,
        transform=get_transforms("train"),
    )
    val_ds = HemorrhageDataset(
        manifest_csv_path=str(val_csv),
        data_root_dir=args.data_root,
        transform=get_transforms("val"),
    )

    # DataLoaders
    # Note: On Windows, num_workers=0 avoids multi-processing spawn overhead
    num_workers = 0 if os.name == "nt" else 2
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=num_workers, pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available()
    )

    # Class mapping
    with open("configs/dataset.yaml", "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)["dataset"]
    class_to_idx = {c: i for i, c in enumerate(ds_cfg["classes"])}

    # Build Model
    model = build_model(
        model_type=args.model_type,
        num_classes=ds_cfg["num_classes"],
        pretrained=args.pretrained,
    )

    criterion = get_loss_criterion("cross_entropy", label_smoothing=0.05)

    # Staged Optimizer setup
    if args.freeze_epochs > 0:
        print(f"[*] Stage 1: Freezing backbone for {args.freeze_epochs} warmup epochs...")
        model.freeze_backbone()
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr * 2, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    # Trainer
    trainer = HemorrhageTrainer(
        model=model,
        model_type=args.model_type,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        config={
            "mixed_precision": torch.cuda.is_available(),
            "preprocessing": ds_cfg,
        },
        class_to_idx=class_to_idx,
    )

    # Fit Stage 1 (if warmup requested)
    if args.freeze_epochs > 0 and args.epochs > args.freeze_epochs:
        trainer.fit(
            epochs=args.freeze_epochs,
            early_stopping_patience=args.freeze_epochs + 1,
            checkpoint_dir=args.output_dir,
        )

        print(f"\n[*] Stage 2: Unfreezing top backbone blocks for fine-tuning...")
        model.unfreeze_top_blocks(num_blocks=3)
        # Re-initialize optimizer with lower learning rate for fine-tuning
        optimizer = torch.optim.AdamW(
            [
                {"params": model.features.parameters(), "lr": args.lr * 0.1},
                {"params": [p for n, p in model.named_parameters() if not n.startswith("features")], "lr": args.lr},
            ],
            weight_decay=args.weight_decay,
        )
        trainer.optimizer = optimizer
        trainer.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs - args.freeze_epochs, eta_min=1e-6
        )

        remaining_epochs = args.epochs - args.freeze_epochs
        trainer.fit(
            epochs=remaining_epochs,
            early_stopping_patience=6,
            checkpoint_dir=args.output_dir,
        )
    else:
        trainer.fit(
            epochs=args.epochs,
            early_stopping_patience=6,
            checkpoint_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()

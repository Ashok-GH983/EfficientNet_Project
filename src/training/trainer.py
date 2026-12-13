"""Training pipeline with staged transfer learning, early stopping, and metric tracking."""

from pathlib import Path
from typing import Dict, Any, Optional
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.training.checkpoint import save_checkpoint
from src.evaluation.metrics import calculate_classification_metrics


class HemorrhageTrainer:
    """
    Standardized trainer for Baseline (Model A) and Proposed CBAM (Model B).
    """
    def __init__(
        self,
        model: nn.Module,
        model_type: str,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        device: Optional[torch.device] = None,
        config: Optional[Dict[str, Any]] = None,
        class_to_idx: Optional[Dict[str, int]] = None,
    ):
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.model = model.to(self.device)
        self.model_type = model_type
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config or {}
        self.class_to_idx = class_to_idx or {}
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        self.class_names = [self.idx_to_class[i] for i in range(len(self.class_to_idx))]

        self.mixed_precision = self.config.get("mixed_precision", True) and (self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler('cuda') if self.mixed_precision else None

        self.history = {
            "train_loss": [],
            "train_acc": [],
            "train_macro_f1": [],
            "val_loss": [],
            "val_acc": [],
            "val_macro_f1": [],
            "learning_rates": [],
        }

        self.best_val_macro_f1 = -1.0
        self.best_epoch = -1
        self.best_checkpoint_path = ""

    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_targets = []

        for images, targets, _ in self.train_loader:
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            if self.mixed_precision:
                with torch.amp.autocast('cuda'):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, targets)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1).detach().cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.cpu().numpy())

        epoch_loss = total_loss / len(self.train_loader.dataset)
        metrics = calculate_classification_metrics(all_targets, all_preds, class_names=self.class_names)
        return {
            "loss": epoch_loss,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
        }

    @torch.no_grad()
    def evaluate(self, loader: Optional[DataLoader] = None) -> Dict[str, Any]:
        target_loader = loader or self.val_loader
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []
        all_probs = []

        for images, targets, _ in target_loader:
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            if self.mixed_precision:
                with torch.amp.autocast('cuda'):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, targets)
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)

            total_loss += loss.item() * images.size(0)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)

            all_probs.extend(probs)
            all_preds.extend(preds)
            all_targets.extend(targets.cpu().numpy())

        epoch_loss = total_loss / len(target_loader.dataset)
        metrics = calculate_classification_metrics(
            all_targets, all_preds, y_prob=np.array(all_probs), class_names=self.class_names
        )
        metrics["loss"] = epoch_loss
        return metrics

    def fit(
        self,
        epochs: int = 25,
        early_stopping_patience: int = 6,
        checkpoint_dir: str = "artifacts/checkpoints",
    ) -> Dict[str, Any]:
        """
        Execute full training loop across epochs with checkpoint saving and early stopping.
        """
        chk_dir = Path(checkpoint_dir)
        chk_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_filename = f"{self.model_type}_best.pth"
        best_chk_path = chk_dir / checkpoint_filename

        patience_counter = 0
        start_time = time.time()

        print(f"\n{'='*70}")
        print(f"[*] Starting Training: {self.model_type.upper()} on {self.device} (AMP: {self.mixed_precision})")
        print(f"    - Epochs: {epochs} | Batch size: {self.train_loader.batch_size}")
        print(f"    - Train samples: {len(self.train_loader.dataset)} | Val samples: {len(self.val_loader.dataset)}")
        print(f"{'='*70}\n")

        for epoch in range(1, epochs + 1):
            ep_start = time.time()
            train_metrics = self.train_epoch()
            val_metrics = self.evaluate(self.val_loader)

            current_lr = self.optimizer.param_groups[0]["lr"]
            if self.scheduler is not None:
                self.scheduler.step()

            # Record history
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["train_acc"].append(train_metrics["accuracy"])
            self.history["train_macro_f1"].append(train_metrics["macro_f1"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_acc"].append(val_metrics["accuracy"])
            self.history["val_macro_f1"].append(val_metrics["macro_f1"])
            self.history["learning_rates"].append(current_lr)

            ep_time = time.time() - ep_start
            val_f1 = val_metrics["macro_f1"]

            print(
                f"Epoch {epoch:02d}/{epochs:02d} [{ep_time:.1f}s] - "
                f"Train Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f}, F1: {train_metrics['macro_f1']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}, F1: {val_f1:.4f} | LR: {current_lr:.6f}"
            )

            # Checkpoint saving
            if val_f1 > self.best_val_macro_f1:
                self.best_val_macro_f1 = val_f1
                self.best_epoch = epoch
                patience_counter = 0

                save_checkpoint(
                    model=self.model,
                    model_type=self.model_type,
                    epoch=epoch,
                    metric_name="val_macro_f1",
                    metric_value=val_f1,
                    class_to_idx=self.class_to_idx,
                    preprocessing_config=self.config.get("preprocessing", {}),
                    model_config=self.config.get("model", {}),
                    training_config=self.config.get("training", {}),
                    history=self.history,
                    output_path=str(best_chk_path),
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                )
                self.best_checkpoint_path = str(best_chk_path)
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    print(f"\n[!] Early stopping triggered at epoch {epoch} (No improvement for {early_stopping_patience} epochs).")
                    break

        total_time = time.time() - start_time
        print(f"\n{'='*70}")
        print(f"[+] Training Complete for {self.model_type.upper()} in {total_time / 60:.2f} mins.")
        print(f"    - Best Epoch: {self.best_epoch} | Best Val Macro F1: {self.best_val_macro_f1:.4f}")
        print(f"    - Best Checkpoint: {self.best_checkpoint_path}")
        print(f"{'='*70}\n")

        self.plot_training_curves(f"artifacts/visualizations/{self.model_type}_learning_curves.png")
        return {
            "best_epoch": self.best_epoch,
            "best_val_macro_f1": self.best_val_macro_f1,
            "best_checkpoint_path": self.best_checkpoint_path,
            "history": self.history,
        }

    def plot_training_curves(self, output_path: str) -> None:
        """Plot loss and accuracy progression."""
        epochs = range(1, len(self.history["train_loss"]) + 1)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

        # Loss curve
        ax1.plot(epochs, self.history["train_loss"], "b-o", label="Train Loss")
        ax1.plot(epochs, self.history["val_loss"], "r-s", label="Val Loss")
        ax1.set_title(f"{self.model_type.upper()} - Cross-Entropy Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.grid(True, linestyle="--", alpha=0.6)
        ax1.legend()

        # Macro F1 curve
        ax1_twin = ax2
        ax1_twin.plot(epochs, self.history["train_macro_f1"], "b-o", label="Train Macro F1")
        ax1_twin.plot(epochs, self.history["val_macro_f1"], "g-s", label="Val Macro F1")
        ax1_twin.set_title(f"{self.model_type.upper()} - Macro F1 Score")
        ax1_twin.set_xlabel("Epoch")
        ax1_twin.set_ylabel("Macro F1")
        ax1_twin.grid(True, linestyle="--", alpha=0.6)
        ax1_twin.legend()

        fig.tight_layout()
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file, bbox_inches="tight")
        plt.close(fig)
        print(f"[+] Learning curves exported to: {out_file.resolve()}")

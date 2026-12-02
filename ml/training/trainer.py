"""Model architecture builder and training engine for DermAI skin lesion classification."""

import copy
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
import torchvision.models as models

from ml.preprocessing.transforms import IMAGENET_MEAN, IMAGENET_STD, DEFAULT_IMAGE_SIZE


def build_model(
    architecture: str = "mobilenet_v3_large",
    num_classes: int = 7,
    pretrained: bool = True
) -> nn.Module:
    """Build deep convolutional neural network for transfer learning.
    
    Replaces final classification head to output predictions for `num_classes`.
    """
    arch = architecture.lower().strip()

    if arch in ("mobilenet_v3_large", "mobilenet_v3"):
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)

    elif arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)

    elif arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)

    else:
        raise ValueError(f"Unsupported architecture '{architecture}'. Choose 'mobilenet_v3_large', 'mobilenet_v3_small', or 'efficientnet_b0'.")

    return model


class EarlyStopping:
    """Monitors validation metric and triggers early stop when no improvement is observed."""

    def __init__(self, patience: int = 5, mode: str = "max", min_delta: float = 1e-4):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.counter = 0
        self.best_score: Optional[float] = None
        self.early_stop = False

    def __call__(self, current_score: float) -> bool:
        if self.best_score is None:
            self.best_score = current_score
            return True

        if self.mode == "max":
            improved = current_score > (self.best_score + self.min_delta)
        else:
            improved = current_score < (self.best_score - self.min_delta)

        if improved:
            self.best_score = current_score
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False


class LesionTrainer:
    """Manages training loop, validation, metrics computation, and checkpoint preservation."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        class_mapping: Dict,
        architecture: str = "mobilenet_v3_large",
        device: Optional[str] = None,
        learning_rate: float = 3e-4,
        weight_decay: float = 1e-2,
        class_weights: Optional[torch.Tensor] = None,
        checkpoint_dir: str = "models/checkpoints",
        reports_dir: str = "reports/figures"
    ):
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        print(f"[*] Training initialized on compute device: {self.device}")

        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.class_mapping = class_mapping
        self.num_classes = class_mapping.get("num_classes", len(class_mapping.get("classes", [])))
        self.architecture = architecture
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        # Loss function with optional class weighting
        if class_weights is not None:
            weights_tensor = class_weights.to(self.device)
            self.criterion = nn.CrossEntropyLoss(weight=weights_tensor)
            print("[+] Configured inverse-frequency class-weighted CrossEntropyLoss.")
        else:
            self.criterion = nn.CrossEntropyLoss()

        # Optimizer and scheduler
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=20, eta_min=1e-6)

        # History tracking
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "val_macro_f1": []
        }

    def train_epoch(self) -> Tuple[float, float]:
        """Execute one complete training epoch."""
        self.model.train()
        running_loss = 0.0
        all_preds = []
        all_targets = []

        for images, targets, _ in self.train_loader:
            images = images.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1).detach().cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.detach().cpu().numpy())

        epoch_loss = running_loss / len(self.train_loader.dataset)
        epoch_acc = accuracy_score(all_targets, all_preds)
        return epoch_loss, epoch_acc

    @torch.inference_mode()
    def validate_epoch(self) -> Tuple[float, float, float]:
        """Execute validation epoch and return (val_loss, accuracy, macro_f1)."""
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_targets = []

        for images, targets, _ in self.val_loader:
            images = images.to(self.device)
            targets = targets.to(self.device)

            outputs = self.model(images)
            loss = self.criterion(outputs, targets)

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.cpu().numpy())

        val_loss = running_loss / len(self.val_loader.dataset)
        val_acc = accuracy_score(all_targets, all_preds)
        val_macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
        return val_loss, val_acc, val_macro_f1

    def fit(self, num_epochs: int = 15, patience: int = 4) -> Dict:
        """Run complete model training with validation and early stopping."""
        early_stopping = EarlyStopping(patience=patience, mode="max")
        best_f1 = -1.0
        best_state = None
        best_epoch = 0

        print("\n" + "=" * 70)
        print(f"Beginning Training: {self.architecture} ({num_epochs} Epochs)")
        print(f"Device: {self.device} | Early Stopping Patience: {patience}")
        print("=" * 70)

        try:
            for epoch in range(1, num_epochs + 1):
                t0 = time.time()
                train_loss, train_acc = self.train_epoch()
                val_loss, val_acc, val_macro_f1 = self.validate_epoch()
                self.scheduler.step()
                elapsed = time.time() - t0

                self.history["train_loss"].append(train_loss)
                self.history["val_loss"].append(val_loss)
                self.history["train_acc"].append(train_acc)
                self.history["val_acc"].append(val_acc)
                self.history["val_macro_f1"].append(val_macro_f1)

                is_best = early_stopping(val_macro_f1)
                if is_best:
                    best_f1 = val_macro_f1
                    best_epoch = epoch
                    best_state = copy.deepcopy(self.model.state_dict())
                    self.save_checkpoint(
                        epoch=epoch,
                        val_loss=val_loss,
                        val_acc=val_acc,
                        val_macro_f1=val_macro_f1,
                        state_dict=best_state,
                        filename="mobilenet_v3_best.pth"
                    )

                tag = "(*BEST*)" if is_best else ""
                print(
                    f"Epoch [{epoch:2d}/{num_epochs:2d}] ({elapsed:4.1f}s) | "
                    f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:.1f}% | "
                    f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:.1f}% Macro-F1: {val_macro_f1:.4f} {tag}"
                )

                if early_stopping.early_stop:
                    print(f"\n[!] Early stopping triggered at epoch {epoch}. Validation Macro-F1 has not improved in {patience} epochs.")
                    break

        except KeyboardInterrupt:
            print("\n[!] Training manually interrupted. Preserving best checkpoint achieved so far.")

        print(f"\n[+] Training finished. Best Validation Macro-F1: {best_f1:.4f} (at Epoch {best_epoch})")
        return self.history

    def save_checkpoint(
        self,
        epoch: int,
        val_loss: float,
        val_acc: float,
        val_macro_f1: float,
        state_dict: Dict,
        filename: str = "mobilenet_v3_best.pth"
    ):
        """Save reproducible PyTorch checkpoint with full metadata and mappings."""
        save_path = self.checkpoint_dir / filename
        checkpoint_payload = {
            "epoch": epoch,
            "architecture": self.architecture,
            "model_state_dict": state_dict,
            "class_mapping": self.class_mapping,
            "num_classes": self.num_classes,
            "input_size": list(DEFAULT_IMAGE_SIZE),
            "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
            "metrics": {
                "val_loss": float(val_loss),
                "val_accuracy": float(val_acc),
                "val_macro_f1": float(val_macro_f1)
            },
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "model_version": f"{self.architecture}-v1"
        }
        torch.save(checkpoint_payload, save_path)
        print(f"[+] Saved best model checkpoint to: {save_path}")

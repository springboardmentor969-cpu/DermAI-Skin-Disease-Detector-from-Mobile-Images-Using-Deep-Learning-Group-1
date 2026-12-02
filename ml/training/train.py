"""CLI training entry point for DermAI skin lesion classification."""

import argparse
import json
import os
import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset

from ml.data.dataset import SkinLesionDataset
from ml.data.split import get_class_mapping, load_split
from ml.preprocessing.transforms import get_inference_transforms, get_training_transforms
from ml.training.trainer import LesionTrainer, build_model


def run_training(
    architecture: str = "mobilenet_v3_large",
    epochs: int = 15,
    batch_size: int = 32,
    learning_rate: float = 3e-4,
    smoke_test: bool = False,
    device_arg: str = "auto",
    checkpoint_dir: str = "models/checkpoints"
):
    """Execute model training pipeline."""
    # 1. Device selection
    if device_arg == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_arg

    print("=" * 70)
    print("DermAI Deep Learning Training Pipeline")
    print(f"Architecture: {architecture} | Device: {device} | Smoke Test: {smoke_test}")
    print("=" * 70)

    # 2. Load class mapping and splits
    class_mapping = get_class_mapping()
    num_classes = class_mapping["num_classes"]
    class_to_idx = class_mapping["class_to_idx"]

    train_df = load_split("train")
    val_df = load_split("validation")

    print(f"[*] Loaded splits: Train={len(train_df)} samples, Val={len(val_df)} samples across {num_classes} classes.")

    # 3. Setup datasets and augmentations
    train_transform = get_training_transforms()
    val_transform = get_inference_transforms()

    train_dataset = SkinLesionDataset(
        split_data=train_df,
        transform=train_transform,
        class_to_idx=class_to_idx
    )
    val_dataset = SkinLesionDataset(
        split_data=val_df,
        transform=val_transform,
        class_to_idx=class_to_idx
    )

    # If smoke test, use a small representative subset
    if smoke_test:
        print("[!] Smoke-test mode enabled: Training on 32 samples for 1 epoch to verify pipeline.")
        epochs = 1
        batch_size = min(batch_size, 16)
        train_dataset = Subset(train_dataset, range(min(32, len(train_dataset))))
        val_dataset = Subset(val_dataset, range(min(16, len(val_dataset))))
        class_weights = None
    else:
        # Calculate inverse-frequency class weights for training split
        class_weights = train_dataset.get_class_weights()

    # 4. DataLoaders
    # On Windows, num_workers=0 avoids multiprocessing spawn overhead
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device == "cuda")
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device == "cuda")
    )

    # 5. Build model
    model = build_model(architecture=architecture, num_classes=num_classes, pretrained=True)

    # 6. Initialize trainer
    trainer = LesionTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        class_mapping=class_mapping,
        architecture=architecture,
        device=device,
        learning_rate=learning_rate,
        class_weights=class_weights,
        checkpoint_dir=checkpoint_dir
    )

    # 7. Execute training
    history = trainer.fit(num_epochs=epochs, patience=4)
    print("\n[+] Training execution completed successfully.")
    return history


def main():
    parser = argparse.ArgumentParser(description="Train DermAI Skin Lesion CNN Classifier")
    parser.add_argument("--arch", type=str, default="mobilenet_v3_large", choices=["mobilenet_v3_large", "mobilenet_v3_small", "efficientnet_b0"], help="Backbone architecture")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs (default: 15)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate (default: 0.0003)")
    parser.add_argument("--smoke-test", action="store_true", help="Run 1-epoch smoke test on small subset")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Compute device")
    parser.add_argument("--checkpoint-dir", type=str, default="models/checkpoints", help="Output checkpoint directory")
    args = parser.parse_args()

    run_training(
        architecture=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        smoke_test=args.smoke_test,
        device_arg=args.device,
        checkpoint_dir=args.checkpoint_dir
    )


if __name__ == "__main__":
    main()

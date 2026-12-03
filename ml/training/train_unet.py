
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

from ml.training.unet import UNet
from ml.training.segmentation_dataset import create_dataloaders


# -----------------------------
# Configuration
# -----------------------------

ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "ml/data/segmentation/images"

MASK_DIR = (
    ROOT / "ml/data/segmentation/masks"
    / "ISIC2018_Task1_Training_GroundTruth"
)

CHECKPOINT_PATH = (
    ROOT / "ml/training/best_unet_segmentation.pt"
)

IMAGE_SIZE = 256
BATCH_SIZE = 8
EPOCHS = 30
LEARNING_RATE = 0.001

SEED = 42

torch.manual_seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# -----------------------------
# Dataset
# -----------------------------

train_loader, val_loader = create_dataloaders(
    IMAGE_DIR,
    MASK_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    seed=SEED
)

print("Training samples:", len(train_loader.dataset))
print("Validation samples:", len(val_loader.dataset))


# -----------------------------
# Model
# -----------------------------

model = UNet(
    in_channels=3,
    out_channels=1
).to(device)

optimizer = Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

bce_loss = nn.BCEWithLogitsLoss()


# -----------------------------
# Dice Loss
# -----------------------------

def dice_loss(logits, targets, smooth=1.0):

    probabilities = torch.sigmoid(logits)

    probabilities = probabilities.view(-1)
    targets = targets.view(-1)

    intersection = (probabilities * targets).sum()

    dice = (
        2.0 * intersection + smooth
    ) / (
        probabilities.sum() + targets.sum() + smooth
    )

    return 1.0 - dice


def calculate_dice(logits, targets, smooth=1.0):

    predictions = (
        torch.sigmoid(logits) > 0.5
    ).float()

    predictions = predictions.view(-1)
    targets = targets.view(-1)

    intersection = (predictions * targets).sum()

    return (
        2.0 * intersection + smooth
    ) / (
        predictions.sum() + targets.sum() + smooth
    )


# -----------------------------
# Mixed Precision
# -----------------------------

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(device.type == "cuda")
)


# -----------------------------
# Training
# -----------------------------

best_val_dice = 0.0

for epoch in range(EPOCHS):

    model.train()

    train_loss_total = 0.0

    train_bar = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS} - Training"
    )

    for images, masks in train_bar:

        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type=device.type,
            enabled=(device.type == "cuda")
        ):

            outputs = model(images)

            loss = (
                0.5 * bce_loss(outputs, masks)
                + 0.5 * dice_loss(outputs, masks)
            )

        scaler.scale(loss).backward()

        scaler.step(optimizer)
        scaler.update()

        train_loss_total += loss.item()

        train_bar.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    avg_train_loss = (
        train_loss_total / len(train_loader)
    )


    # -----------------------------
    # Validation
    # -----------------------------

    model.eval()

    val_loss_total = 0.0
    val_dice_total = 0.0

    with torch.no_grad():

        for images, masks in tqdm(
            val_loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS} - Validation"
        ):

            images = images.to(device)
            masks = masks.to(device)

            with torch.amp.autocast(
                device_type=device.type,
                enabled=(device.type == "cuda")
            ):

                outputs = model(images)

                loss = (
                    0.5 * bce_loss(outputs, masks)
                    + 0.5 * dice_loss(outputs, masks)
                )

            val_loss_total += loss.item()

            val_dice_total += calculate_dice(
                outputs.float(),
                masks
            ).item()

    avg_val_loss = val_loss_total / len(val_loader)

    avg_val_dice = val_dice_total / len(val_loader)


    # -----------------------------
    # Results
    # -----------------------------

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Training Loss: {avg_train_loss:.4f}")
    print(f"Validation Loss: {avg_val_loss:.4f}")
    print(f"Validation Dice: {avg_val_dice:.4f}")


    # -----------------------------
    # Save Best Model
    # -----------------------------

    if avg_val_dice > best_val_dice:

        best_val_dice = avg_val_dice

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_dice": best_val_dice,
                "image_size": IMAGE_SIZE
            },
            CHECKPOINT_PATH
        )

        print("Best model saved!")


print("\nTraining completed.")
print(f"Best Validation Dice: {best_val_dice:.4f}")
print("Checkpoint:", CHECKPOINT_PATH)

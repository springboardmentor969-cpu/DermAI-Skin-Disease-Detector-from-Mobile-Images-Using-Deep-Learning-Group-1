
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

from ml.training.unet import UNet
from ml.training.segmentation_dataset import create_dataloaders


# Paths
ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "ml/data/segmentation/images"

MASK_DIR = (
    ROOT / "ml/data/segmentation/masks"
    / "ISIC2018_Task1_Training_GroundTruth"
)

CHECKPOINT_PATH = (
    ROOT / "ml/training/best_unet_segmentation.pt"
)

OUTPUT_DIR = ROOT / "ml/training/unet_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 256
BATCH_SIZE = 8
SEED = 42

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# Load validation data
_, val_loader = create_dataloaders(
    IMAGE_DIR,
    MASK_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    seed=SEED
)


# Load trained model
model = UNet(
    in_channels=3,
    out_channels=1
).to(device)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Loaded checkpoint from epoch:", checkpoint["epoch"])
print("Best validation Dice:", checkpoint["best_val_dice"])


# Metrics
def calculate_metrics(predictions, targets, smooth=1e-7):

    predictions = predictions.bool()
    targets = targets.bool()

    intersection = (predictions & targets).sum().item()

    pred_sum = predictions.sum().item()
    target_sum = targets.sum().item()

    dice = (
        2 * intersection + smooth
    ) / (
        pred_sum + target_sum + smooth
    )

    union = (predictions | targets).sum().item()

    iou = (
        intersection + smooth
    ) / (
        union + smooth
    )

    return dice, iou


# Image denormalization
mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])


def denormalize(image):

    image = image.cpu().numpy().transpose(1, 2, 0)

    image = image * std + mean

    return np.clip(image, 0, 1)


# Validation evaluation
dice_scores = []
iou_scores = []

saved_examples = 0
MAX_EXAMPLES = 12

with torch.no_grad():

    for images, masks in val_loader:

        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)

        probabilities = torch.sigmoid(logits)

        predictions = probabilities > 0.5

        for i in range(images.size(0)):

            dice, iou = calculate_metrics(
                predictions[i, 0],
                masks[i, 0] > 0.5
            )

            dice_scores.append(dice)
            iou_scores.append(iou)

            # Save visual examples
            if saved_examples < MAX_EXAMPLES:

                original = denormalize(images[i])

                ground_truth = masks[i, 0].cpu().numpy()

                predicted_mask = (
                    predictions[i, 0].cpu().numpy()
                )

                fig, axes = plt.subplots(1, 3, figsize=(12, 4))

                axes[0].imshow(original)
                axes[0].set_title("Original Image")

                axes[1].imshow(
                    ground_truth,
                    cmap="gray",
                    vmin=0,
                    vmax=1
                )
                axes[1].set_title("Ground Truth")

                axes[2].imshow(
                    predicted_mask,
                    cmap="gray",
                    vmin=0,
                    vmax=1
                )
                axes[2].set_title("U-Net Prediction")

                for ax in axes:
                    ax.axis("off")

                plt.tight_layout()

                output_path = (
                    OUTPUT_DIR
                    / f"comparison_{saved_examples + 1}.png"
                )

                plt.savefig(
                    output_path,
                    dpi=150,
                    bbox_inches="tight"
                )

                plt.close(fig)

                saved_examples += 1


# Final results
mean_dice = float(np.mean(dice_scores))
mean_iou = float(np.mean(iou_scores))

print("\n========== U-NET EVALUATION ==========")

print("Validation images:", len(dice_scores))
print(f"Mean Dice: {mean_dice:.4f} ({mean_dice * 100:.2f}%)")
print(f"Mean IoU:  {mean_iou:.4f} ({mean_iou * 100:.2f}%)")

print("\nVisual comparisons saved to:")
print(OUTPUT_DIR)

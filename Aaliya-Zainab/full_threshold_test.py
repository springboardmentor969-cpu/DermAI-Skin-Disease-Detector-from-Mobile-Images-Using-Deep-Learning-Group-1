
import torch
import numpy as np
from ml.training.unet import UNet
from ml.training.segmentation_dataset import create_dataloaders

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
THRESHOLDS = [0.3, 0.4, 0.5]

checkpoint = torch.load(
    "ml/training/best_unet_segmentation.pt",
    map_location=DEVICE,
    weights_only=False
)

model = UNet().to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

_, loader = create_dataloaders(
    r"ml\data\segmentation\images\ISIC2018_Task1-2_Training_Input",
    r"ml\data\segmentation\masks\ISIC2018_Task1_Training_GroundTruth"
)

dice_scores = {t: [] for t in THRESHOLDS}
iou_scores = {t: [] for t in THRESHOLDS}

print("Evaluating all 519 validation images...")

with torch.no_grad():
    for i, (images, masks) in enumerate(loader):
        images = images.to(DEVICE)
        probabilities = torch.sigmoid(model(images)).cpu().numpy()
        masks = masks.numpy() > 0.5

        for threshold in THRESHOLDS:
            predictions = probabilities > threshold

            for pred, gt in zip(predictions, masks):
                pred = pred.squeeze()
                gt = gt.squeeze()

                intersection = np.logical_and(pred, gt).sum()
                union = np.logical_or(pred, gt).sum()

                dice = (2 * intersection) / (
                    pred.sum() + gt.sum() + 1e-8
                )
                iou = intersection / (union + 1e-8)

                dice_scores[threshold].append(dice)
                iou_scores[threshold].append(iou)

        if (i + 1) % 10 == 0:
            print(f"Processed {min((i+1)*8, 519)}/519")

print("\nFULL VALIDATION RESULTS")
print("=" * 55)

for threshold in THRESHOLDS:
    print(
        f"Threshold {threshold:.1f} | "
        f"Mean Dice: {np.mean(dice_scores[threshold])*100:.2f}% | "
        f"Mean IoU: {np.mean(iou_scores[threshold])*100:.2f}%"
    )

print("\nEvaluation complete. Checkpoint unchanged.")

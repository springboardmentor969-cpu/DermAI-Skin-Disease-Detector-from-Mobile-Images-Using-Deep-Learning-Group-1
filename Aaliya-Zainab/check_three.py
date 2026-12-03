
import torch
import numpy as np
from ml.training.unet import UNet
from ml.training.segmentation_dataset import create_dataloaders

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TARGETS = ["ISIC_0010169", "ISIC_0012510", "ISIC_0015171"]
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]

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

subset = loader.dataset
base = subset.dataset
indices = subset.indices

print("\nTHRESHOLD COMPARISON")
print("=" * 65)

for name in TARGETS:
    pos = next(
        (j for j, k in enumerate(indices)
         if base.pairs[k][0].stem == name),
        None
    )

    if pos is None:
        print(name, "not found")
        continue

    x, y = subset[pos]

    with torch.no_grad():
        probs = torch.sigmoid(
            model(x.unsqueeze(0).to(DEVICE))
        )[0, 0].cpu().numpy()

    gt = y.squeeze().numpy() > 0.5

    print(f"\n{name}")

    for threshold in THRESHOLDS:
        pred = probs > threshold
        intersection = np.logical_and(pred, gt).sum()
        dice = 2 * intersection / (pred.sum() + gt.sum())
        union = np.logical_or(pred, gt).sum()
        iou = intersection / union

        print(
            f"Threshold {threshold:.1f} | "
            f"Dice {dice*100:.2f}% | "
            f"IoU {iou*100:.2f}% | "
            f"Predicted area {pred.mean()*100:.2f}%"
        )

print("\nComplete. Checkpoint unchanged.")

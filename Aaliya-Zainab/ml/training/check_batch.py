import albumentations as A
import matplotlib.pyplot as plt
import numpy as np
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader

from dataset import HAM10000Dataset, CLASSES

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])

train_tf = A.Compose([
    A.Resize(224, 224),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Rotate(limit=30, p=0.7),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02, p=0.7),
    A.Normalize(mean=tuple(MEAN), std=tuple(STD)),
    ToTensorV2(),
])

if __name__ == "__main__":
    ds = HAM10000Dataset("../data/train.csv", "../data/ham10000", train_tf)
    loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=2)
    images, labels = next(iter(loader))
    print(images.shape, labels.shape)

    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for ax, img, lab in zip(axes.flat, images, labels):
        img = img.permute(1, 2, 0).numpy() * STD + MEAN   # undo normalization
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(CLASSES[lab], fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("batch_check.png")
    print("saved batch_check.png")
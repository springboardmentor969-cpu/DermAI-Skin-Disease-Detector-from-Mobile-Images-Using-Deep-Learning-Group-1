
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms


class SegmentationDataset(Dataset):
    def __init__(self, image_dir, mask_dir, image_size=256):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.image_size = image_size

        self.images = sorted(self.image_dir.rglob("*.jpg"))

        self.pairs = []

        for image_path in self.images:
            mask_path = self.mask_dir / (
                image_path.stem + "_segmentation.png"
            )

            if mask_path.exists():
                self.pairs.append((image_path, mask_path))

        self.image_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image = self.image_transform(image)

        mask = mask.resize(
            (self.image_size, self.image_size),
            Image.Resampling.NEAREST
        )

        mask = np.array(mask, dtype=np.uint8)
        mask = (mask > 127).astype(np.float32)

        mask = torch.from_numpy(mask).unsqueeze(0)

        return image, mask


def create_dataloaders(
    image_dir,
    mask_dir,
    image_size=256,
    batch_size=8,
    seed=42
):
    dataset = SegmentationDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        image_size=image_size
    )

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    generator = torch.Generator().manual_seed(seed)

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=generator
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[2]

    IMAGE_DIR = ROOT / "ml/data/segmentation/images"

    MASK_DIR = (
        ROOT / "ml/data/segmentation/masks"
        / "ISIC2018_Task1_Training_GroundTruth"
    )

    train_loader, val_loader = create_dataloaders(
        IMAGE_DIR,
        MASK_DIR,
        image_size=256,
        batch_size=8
    )

    images, masks = next(iter(train_loader))

    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Image batch:", images.shape)
    print("Mask batch:", masks.shape)
    print("Image range:", images.min().item(), images.max().item())
    print("Mask values:", torch.unique(masks))

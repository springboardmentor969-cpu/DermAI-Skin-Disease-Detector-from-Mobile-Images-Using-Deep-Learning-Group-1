from pathlib import Path

import cv2
import pandas as pd
import torch
from torch.utils.data import Dataset

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}


class HAM10000Dataset(Dataset):
    def __init__(self, csv_path, image_root, transform=None):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.transform = transform
        root = Path(image_root)
        self.folders = [
            root / "HAM10000_images_part_1",
            root / "HAM10000_images_part_2",
        ]

    def __len__(self):
        return len(self.df)

    def _find_image(self, image_id):
        for folder in self.folders:
            path = folder / f"{image_id}.jpg"
            if path.exists():
                return path
        raise FileNotFoundError(image_id)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = self._find_image(row["image_id"])

        image = cv2.imread(str(path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            image = self.transform(image=image)["image"]

        label = CLASS_TO_IDX[row["dx"]]
        return image, torch.tensor(label, dtype=torch.long)
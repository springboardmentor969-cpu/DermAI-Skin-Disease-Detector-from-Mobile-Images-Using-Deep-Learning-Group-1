"""PyTorch Dataset implementation for HAM10000 skin lesion classification."""

import os
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple, Union
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset


class SkinLesionDataset(Dataset):
    """Dataset class for loading skin lesion images with diagnostic labels and metadata."""

    def __init__(
        self,
        split_data: Union[str, Path, pd.DataFrame],
        images_dir: Union[str, Path] = "data/raw/images",
        transform: Optional[Callable] = None,
        class_to_idx: Optional[Dict[str, int]] = None,
    ):
        if isinstance(split_data, (str, Path)):
            self.df = pd.read_csv(split_data)
        else:
            self.df = split_data.copy().reset_index(drop=True)

        self.images_dir = Path(images_dir)
        self.transform = transform

        # Detect columns
        self.img_col = next((c for c in ["image_id", "image", "isic_id"] if c in self.df.columns), self.df.columns[0])
        self.label_col = next((c for c in ["dx", "label", "diagnosis"] if c in self.df.columns), None)
        self.lesion_col = next((c for c in ["lesion_id", "patient_id"] if c in self.df.columns), None)

        # Set or infer class mapping
        if class_to_idx is not None:
            self.class_to_idx = class_to_idx
        else:
            classes = sorted(self.df[self.label_col].unique().tolist())
            self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}

        self.idx_to_class = {idx: cls_name for cls_name, idx in self.class_to_idx.items()}

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_image_path(self, image_id: str) -> Path:
        """Find the image path on disk checking possible extensions."""
        img_id = image_id.strip()
        candidates = [
            self.images_dir / f"{img_id}.jpg",
            self.images_dir / f"{img_id}.jpeg",
            self.images_dir / f"{img_id}.png",
            self.images_dir / img_id
        ]
        for c in candidates:
            if c.exists():
                return c
        return candidates[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict[str, str]]:
        row = self.df.iloc[idx]
        image_id = str(row[self.img_col]).strip()
        label_str = str(row[self.label_col]).strip() if self.label_col else ""
        label_idx = self.class_to_idx.get(label_str, -1)

        img_path = self._resolve_image_path(image_id)

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            # Fallback for missing/corrupt image: create blank RGB image for graceful pipeline testing
            image = Image.new("RGB", (224, 224), color=(128, 128, 128))

        if self.transform:
            image = self.transform(image)

        meta = {
            "image_id": image_id,
            "label_name": label_str,
            "lesion_id": str(row[self.lesion_col]) if self.lesion_col else ""
        }

        return image, label_idx, meta

    def get_class_weights(self) -> torch.Tensor:
        """Calculate inverse frequency class weights to address class imbalance."""
        counts = self.df[self.label_col].value_counts()
        total_samples = len(self.df)
        num_classes = len(self.class_to_idx)
        weights = torch.zeros(num_classes, dtype=torch.float32)

        for cls_name, idx in self.class_to_idx.items():
            count = counts.get(cls_name, 1)
            # Standard inverse-frequency weighting
            weights[idx] = total_samples / (num_classes * count)

        return weights

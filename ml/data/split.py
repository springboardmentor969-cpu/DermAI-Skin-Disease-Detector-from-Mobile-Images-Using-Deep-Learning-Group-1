"""Dataset splitting and split loading utilities."""

import json
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd


SPLITS_DIR = Path("data/splits")


def get_class_mapping() -> Dict:
    """Load the canonical class mapping JSON."""
    mapping_path = SPLITS_DIR / "class_mapping.json"
    if not mapping_path.exists():
        raise FileNotFoundError(f"Class mapping not found at {mapping_path}. Run scripts/prepare_dataset.py first.")
    with open(mapping_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_split(split_name: str) -> pd.DataFrame:
    """Load train, validation, or test split CSV."""
    allowed = ["train", "validation", "test"]
    if split_name not in allowed:
        raise ValueError(f"Invalid split '{split_name}'. Choose from {allowed}.")
    split_path = SPLITS_DIR / f"{split_name}.csv"
    if not split_path.exists():
        raise FileNotFoundError(f"Split file {split_path} does not exist. Run scripts/prepare_dataset.py first.")
    return pd.read_csv(split_path)

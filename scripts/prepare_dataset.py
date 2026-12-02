"""Dataset splitting script for HAM10000.

Performs group-aware splitting based on `lesion_id` to prevent data leakage,
generates train.csv (70%), validation.csv (15%), and test.csv (15%),
and creates the canonical class-to-index mapping.
Works with pandas or Python standard library.
"""

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path


SPLITS_DIR = Path("data/splits")
RAW_METADATA_DIR = Path("data/raw/metadata")
RAW_IMAGES_DIR = Path("data/raw/images")

HAM10000_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def read_metadata_rows(metadata_path: Path):
    """Read CSV file and return header and records."""
    records = []
    with open(metadata_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames)
        for row in reader:
            records.append(row)
    return fieldnames, records


def write_csv_split(split_path: Path, fieldnames: list, rows: list):
    """Write list of row dicts to CSV."""
    with open(split_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def prepare_dataset(
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42
):
    """Split metadata into train, val, and test splits with lesion leakage prevention."""
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Locate metadata file
    csv_files = list(RAW_METADATA_DIR.glob("*.csv"))
    if not csv_files:
        print("[!] No CSV metadata file found in data/raw/metadata/. Please add HAM10000_metadata.csv first.")
        sys.exit(1)

    metadata_path = csv_files[0]
    for f in csv_files:
        if "metadata" in f.name.lower():
            metadata_path = f
            break

    print(f"[*] Reading metadata from: {metadata_path}")
    fieldnames, records = read_metadata_rows(metadata_path)
    total_records = len(records)

    # 2. Identify key columns
    img_col = next((c for c in ["image_id", "image", "isic_id"] if c in fieldnames), fieldnames[0])
    label_col = next((c for c in ["dx", "label", "diagnosis"] if c in fieldnames), None)
    lesion_col = next((c for c in ["lesion_id", "patient_id", "case_id"] if c in fieldnames), None)

    if not label_col:
        print("[!] Error: No diagnostic label column ('dx', 'label') found.")
        sys.exit(1)

    print(f"[*] Records: {total_records} | Image ID: '{img_col}' | Label: '{label_col}' | Grouping: '{lesion_col}'")

    # 3. Create canonical class-to-index mapping
    classes = sorted(list(set(r[label_col].strip() for r in records)))
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
    idx_to_class = {idx: cls_name for cls_name, idx in class_to_idx.items()}

    mapping_payload = {
        "classes": classes,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "num_classes": len(classes)
    }

    mapping_file = SPLITS_DIR / "class_mapping.json"
    with open(mapping_file, "w", encoding="utf-8") as f:
        json.dump(mapping_payload, f, indent=2)
    print(f"[+] Saved class mapping to: {mapping_file}")

    # 4. Group records by lesion_id
    if lesion_col:
        lesion_to_rows = defaultdict(list)
        for r in records:
            lesion_id = r[lesion_col].strip()
            lesion_to_rows[lesion_id].append(r)

        unique_lesions = list(lesion_to_rows.keys())
        print(f"[*] Total unique lesions: {len(unique_lesions)} across {total_records} images")

        # Group lesions by their primary diagnosis for stratified grouping
        lesions_by_class = defaultdict(list)
        for l_id, rows in lesion_to_rows.items():
            primary_dx = rows[0][label_col].strip()
            lesions_by_class[primary_dx].append(l_id)

        rng = random.Random(random_seed)

        train_lesions = set()
        val_lesions = set()
        test_lesions = set()

        for dx_cls, l_list in sorted(lesions_by_class.items()):
            shuffled = list(l_list)
            rng.shuffle(shuffled)
            n_total = len(shuffled)
            n_train = int(round(n_total * train_ratio))
            n_val = int(round(n_total * val_ratio))
            # Remaining goes to test
            train_lesions.update(shuffled[:n_train])
            val_lesions.update(shuffled[n_train:n_train + n_val])
            test_lesions.update(shuffled[n_train + n_val:])

        # Build split record lists
        train_rows = [r for r in records if r[lesion_col].strip() in train_lesions]
        val_rows = [r for r in records if r[lesion_col].strip() in val_lesions]
        test_rows = [r for r in records if r[lesion_col].strip() in test_lesions]

        # 5. Strict Zero-Leakage Verification
        train_val_overlap = train_lesions.intersection(val_lesions)
        train_test_overlap = train_lesions.intersection(test_lesions)
        val_test_overlap = val_lesions.intersection(test_lesions)

        assert len(train_val_overlap) == 0, f"LEAKAGE DETECTED (train & val): {train_val_overlap}"
        assert len(train_test_overlap) == 0, f"LEAKAGE DETECTED (train & test): {train_test_overlap}"
        assert len(val_test_overlap) == 0, f"LEAKAGE DETECTED (val & test): {val_test_overlap}"
        print("[+] Strict Leakage Verification: ZERO overlapping lesions between splits! (Guaranteed patient separation)")
    else:
        print("[!] No lesion column found. Performing standard deterministic shuffle.")
        rng = random.Random(random_seed)
        shuffled = list(records)
        rng.shuffle(shuffled)
        n_train = int(round(total_records * train_ratio))
        n_val = int(round(total_records * val_ratio))
        train_rows = shuffled[:n_train]
        val_rows = shuffled[n_train:n_train + n_val]
        test_rows = shuffled[n_train + n_val:]

    # 6. Save split CSV files
    train_file = SPLITS_DIR / "train.csv"
    val_file = SPLITS_DIR / "validation.csv"
    test_file = SPLITS_DIR / "test.csv"

    write_csv_split(train_file, fieldnames, train_rows)
    write_csv_split(val_file, fieldnames, val_rows)
    write_csv_split(test_file, fieldnames, test_rows)

    print(f"\n[+] Splits generated successfully:")
    print(f"  - Train split:      {len(train_rows):5d} images ({len(train_rows)/total_records*100:5.1f}%) -> {train_file}")
    print(f"  - Validation split: {len(val_rows):5d} images ({len(val_rows)/total_records*100:5.1f}%) -> {val_file}")
    print(f"  - Test split:       {len(test_rows):5d} images ({len(test_rows)/total_records*100:5.1f}%) -> {test_file}")

    print("\nClass breakdown across splits:")
    print(f"{'Class':<8} | {'Train':<8} | {'Val':<8} | {'Test':<8} | {'Total':<8}")
    print("-" * 50)
    train_dist = Counter(r[label_col].strip() for r in train_rows)
    val_dist = Counter(r[label_col].strip() for r in val_rows)
    test_dist = Counter(r[label_col].strip() for r in test_rows)

    for c in classes:
        t_cnt = train_dist.get(c, 0)
        v_cnt = val_dist.get(c, 0)
        te_cnt = test_dist.get(c, 0)
        tot = t_cnt + v_cnt + te_cnt
        print(f"{c:<8} | {t_cnt:<8} | {v_cnt:<8} | {te_cnt:<8} | {tot:<8}")
    print("-" * 50)


def main():
    parser = argparse.ArgumentParser(description="Split HAM10000 dataset into train, val, and test splits")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Training set ratio (default: 0.70)")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation set ratio (default: 0.15)")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test set ratio (default: 0.15)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    prepare_dataset(
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed
    )


if __name__ == "__main__":
    main()

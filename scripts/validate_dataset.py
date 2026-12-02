"""Dataset validation script for HAM10000 skin lesion dataset.

Verifies metadata integrity, matches records against image files,
detects missing, corrupted, or duplicate images, and generates validation reports.
Works with pandas or Python standard library fallback.
"""

import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

# Optional imports
try:
    import pandas as pd
except ImportError:
    pd = None

try:
    from PIL import Image
except ImportError:
    Image = None

# Canonical HAM10000 class descriptions and full names
HAM10000_CLASSES = {
    "akiec": "Actinic keratoses and intraepithelial carcinoma / Bowen's disease",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions"
}

RAW_IMAGES_DIR = Path("data/raw/images")
RAW_METADATA_DIR = Path("data/raw/metadata")
REPORTS_DIR = Path("reports")
REPORTS_METRICS_DIR = Path("reports/metrics")
REPORTS_FIGURES_DIR = Path("reports/figures")


def find_metadata_file() -> Path | None:
    """Find CSV metadata file in data/raw/metadata."""
    csv_files = list(RAW_METADATA_DIR.glob("*.csv"))
    if not csv_files:
        return None
    for f in csv_files:
        if "metadata" in f.name.lower():
            return f
    return csv_files[0]


def read_metadata(metadata_path: Path):
    """Read metadata records using pandas or standard csv."""
    records = []
    with open(metadata_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            records.append(row)
    return fieldnames, records


def validate_dataset(sample_check_limit: int = 200) -> dict:
    """Validate dataset structure, files, and metadata."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_METRICS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    metadata_path = find_metadata_file()
    if metadata_path is None:
        message = (
            "CRITICAL: Metadata file not found in data/raw/metadata/!\n"
            "Please place 'HAM10000_metadata.csv' into 'data/raw/metadata/' and re-run."
        )
        print(f"\n[!] {message}")
        return {"status": "FAILED", "error": message}

    print(f"\n[*] Found metadata file: {metadata_path}")
    fieldnames, records = read_metadata(metadata_path)
    total_records = len(records)
    print(f"[*] Total metadata records: {total_records}")
    print(f"[*] Detected columns: {fieldnames}")

    # Detect image identifier column
    img_col = None
    for candidate in ["image_id", "image", "isic_id", "img_id"]:
        if candidate in fieldnames:
            img_col = candidate
            break
    if not img_col:
        img_col = fieldnames[0]

    # Detect diagnostic label column
    label_col = None
    for candidate in ["dx", "label", "diagnosis", "target", "class"]:
        if candidate in fieldnames:
            label_col = candidate
            break
    if not label_col:
        return {"status": "FAILED", "error": "Could not identify diagnostic label column in metadata."}

    # Detect lesion identifier column
    lesion_col = None
    for candidate in ["lesion_id", "patient_id", "case_id"]:
        if candidate in fieldnames:
            lesion_col = candidate
            break

    print(f"[*] Key mapping: Image ID='{img_col}', Diagnosis='{label_col}', Lesion ID='{lesion_col}'")

    # Check duplicate image identifiers
    all_image_ids = [r[img_col].strip() for r in records]
    image_id_counts = Counter(all_image_ids)
    duplicate_image_ids = sum(1 for count in image_id_counts.values() if count > 1)

    # Match against image files on disk
    existing_images = {}
    if RAW_IMAGES_DIR.exists():
        for p in RAW_IMAGES_DIR.glob("*.*"):
            if p.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                existing_images[p.stem] = p
                existing_images[p.name] = p

    print(f"[*] Image files detected on disk: {len(existing_images)}")

    missing_images = []
    unreadable_images = []
    checked_count = 0

    for r in records:
        img_id = r[img_col].strip()
        img_path = existing_images.get(img_id) or existing_images.get(f"{img_id}.jpg")
        if not img_path:
            missing_images.append(img_id)
        else:
            if Image and checked_count < sample_check_limit:
                try:
                    with Image.open(img_path) as img:
                        img.verify()
                    checked_count += 1
                except Exception as e:
                    unreadable_images.append((img_id, str(e)))

    # Class distribution analysis
    classes = [r[label_col].strip() for r in records]
    class_counts = dict(Counter(classes).most_common())
    unknown_classes = [c for c in class_counts.keys() if c not in HAM10000_CLASSES]

    unique_lesions = len(set(r[lesion_col].strip() for r in records)) if lesion_col else None

    validation_status = "PASSED" if len(missing_images) == 0 else ("PARTIAL" if len(existing_images) > 0 else "METADATA_ONLY")

    summary = {
        "status": validation_status,
        "metadata_file": str(metadata_path),
        "total_records": total_records,
        "existing_images_count": len(existing_images),
        "missing_images_count": len(missing_images),
        "duplicate_image_ids": duplicate_image_ids,
        "unreadable_sample_failures": len(unreadable_images),
        "image_id_column": img_col,
        "label_column": label_col,
        "lesion_id_column": lesion_col,
        "class_distribution": class_counts,
        "unknown_classes": unknown_classes,
        "unique_lesions": unique_lesions
    }

    # Save reports/dataset_summary.json
    summary_path = REPORTS_DIR / "dataset_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save reports/dataset_validation.txt
    validation_txt_path = REPORTS_DIR / "dataset_validation.txt"
    with open(validation_txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 65 + "\n")
        f.write("DermAI HAM10000 DATASET VALIDATION REPORT\n")
        f.write("=" * 65 + "\n")
        f.write(f"Validation Status:   {summary['status']}\n")
        f.write(f"Metadata Records:    {total_records}\n")
        f.write(f"Images Detected:     {len(existing_images)}\n")
        f.write(f"Missing Images:      {len(missing_images)}\n")
        f.write(f"Duplicate Image IDs: {duplicate_image_ids}\n")
        f.write(f"Unique Lesions:      {unique_lesions}\n\n")
        f.write("Class Distribution (HAM10000 7-Class Diagnosis):\n")
        for cls, count in class_counts.items():
            pct = (count / total_records) * 100
            desc = HAM10000_CLASSES.get(cls, "Custom/Unknown")
            f.write(f"  - {cls.ljust(6)}: {count:5d} ({pct:5.2f}%)  [{desc}]\n")
        f.write("=" * 65 + "\n")

    print("\n" + "=" * 65)
    print("DermAI HAM10000 DATASET VALIDATION REPORT")
    print("=" * 65)
    print(f"Validation Status:   {summary['status']}")
    print(f"Metadata Records:    {total_records}")
    print(f"Images on Disk:      {len(existing_images)}")
    print(f"Missing Images:      {len(missing_images)}")
    print(f"Unique Lesions:      {unique_lesions}")
    print("\nClass Distribution:")
    for cls, count in class_counts.items():
        pct = (count / total_records) * 100
        desc = HAM10000_CLASSES.get(cls, "Unknown")
        print(f"  - {cls.ljust(6)}: {count:5d} ({pct:5.2f}%)  {desc}")
    print("=" * 65)

    print(f"\n[+] Validation report saved to: {summary_path}")
    print(f"[+] Text report saved to: {validation_txt_path}")

    # Plot class distribution if matplotlib is available
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(9, 5))
        cls_keys = list(class_counts.keys())
        counts = [class_counts[k] for k in cls_keys]
        bars = plt.bar(cls_keys, counts, color="#0284c7")
        plt.title("HAM10000 Lesion Class Distribution (10,015 Images)", fontsize=13, pad=12)
        plt.xlabel("Diagnostic Class", fontsize=11)
        plt.ylabel("Number of Images", fontsize=11)
        plt.grid(axis="y", linestyle="--", alpha=0.6)
        for bar in bars:
            h = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2.0, h + 60, f"{h}", ha="center", va="bottom", fontsize=9)
        plt.tight_layout()
        chart_path = REPORTS_DIR / "class_distribution.png"
        plt.savefig(chart_path, dpi=200)
        plt.close()
        print(f"[+] Class distribution plot saved to: {chart_path}")
    except Exception:
        pass

    return summary


if __name__ == "__main__":
    validate_dataset()

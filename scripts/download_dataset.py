"""Dataset download helper script for HAM10000 dataset.

Supports:
1. Status check of existing raw data files.
2. Official Harvard Dataverse direct API download with progress display.
3. Manual download instructions.
"""

import os
import sys
import argparse
import urllib.request
import zipfile
import csv
from pathlib import Path


RAW_IMAGES_DIR = Path("data/raw/images")
RAW_METADATA_DIR = Path("data/raw/metadata")

DATAVERSE_BASE_URL = "https://dataverse.harvard.edu/api/access/datafile"
DATAVERSE_FILES = {
    "metadata": {
        "id": 4338392,
        "name": "HAM10000_metadata.tab",
        "size_bytes": 830428,
        "size_display": "~830 KB"
    },
    "images_part_1": {
        "id": 3172585,
        "name": "HAM10000_images_part_1.zip",
        "size_bytes": 1366522108,
        "size_display": "~1.37 GB"
    },
    "images_part_2": {
        "id": 3172584,
        "name": "HAM10000_images_part_2.zip",
        "size_bytes": 1403566547,
        "size_display": "~1.40 GB"
    }
}


def print_manual_instructions():
    """Print step-by-step instructions for manual dataset download."""
    print("=" * 70)
    print("HAM10000 DATASET: MANUAL DOWNLOAD INSTRUCTIONS")
    print("=" * 70)
    print("\n1. Visit the official Harvard Dataverse dataset repository:")
    print("   https://doi.org/10.7910/DVN/DBW86T")
    print("   Or ISIC Archive: https://challenge.isic-archive.com/data/")
    print("\n2. Download the following required files:")
    print("   - HAM10000_images_part_1.zip (~1.37 GB)")
    print("   - HAM10000_images_part_2.zip (~1.40 GB)")
    print("   - HAM10000_metadata.tab / HAM10000_metadata.csv (~830 KB)")
    print("\n3. Extract all images (.jpg) from both ZIP files directly into:")
    print(f"   {RAW_IMAGES_DIR.resolve()}/")
    print("   (Ensure filenames like ISIC_0024306.jpg are located directly inside this folder)")
    print("\n4. Place the metadata CSV file into:")
    print(f"   {RAW_METADATA_DIR.resolve()}/HAM10000_metadata.csv")
    print("\n5. Run the validation script to verify:")
    print("   python scripts/validate_dataset.py")
    print("=" * 70)


def check_existing_files():
    """Check currently present files in the raw dataset directories."""
    RAW_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    RAW_METADATA_DIR.mkdir(parents=True, exist_ok=True)
    
    image_count = len(list(RAW_IMAGES_DIR.glob("*.jpg"))) + len(list(RAW_IMAGES_DIR.glob("*.png")))
    metadata_files = list(RAW_METADATA_DIR.glob("*.csv")) + list(RAW_METADATA_DIR.glob("*.tab"))
    
    print("\n[Current Directory Status]")
    print(f"- Images in {RAW_IMAGES_DIR}: {image_count} found")
    print(f"- Metadata in {RAW_METADATA_DIR}: {[f.name for f in metadata_files] or 'None found'}")
    return image_count, metadata_files


def download_file(file_info: dict, dest_path: Path):
    """Download a file with progress reporting."""
    file_id = file_info["id"]
    url = f"{DATAVERSE_BASE_URL}/{file_id}"
    expected_size = file_info["size_bytes"]
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n[*] Downloading {file_info['name']} ({file_info['size_display']})...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) DermAI-Downloader/1.0"})

    with urllib.request.urlopen(req) as response, open(dest_path, "wb") as out_file:
        downloaded = 0
        block_size = 1024 * 1024  # 1 MB blocks
        while True:
            buffer = response.read(block_size)
            if not buffer:
                break
            downloaded += len(buffer)
            out_file.write(buffer)
            percent = (downloaded / expected_size * 100) if expected_size > 0 else 0
            mb_done = downloaded / (1024 * 1024)
            mb_total = expected_size / (1024 * 1024)
            sys.stdout.write(f"\r    -> [{percent:5.1f}%] {mb_done:6.1f} MB / {mb_total:6.1f} MB")
            sys.stdout.flush()
    print("\n[+] Download complete.")


def convert_tab_to_csv(tab_path: Path, csv_path: Path):
    """Convert tab-separated Dataverse metadata into standard CSV."""
    print(f"[*] Converting {tab_path.name} to CSV format at {csv_path.name}...")
    with open(tab_path, "r", encoding="utf-8") as in_f, open(csv_path, "w", newline="", encoding="utf-8") as out_f:
        reader = csv.reader(in_f, delimiter="\t")
        writer = csv.writer(out_f)
        for row in reader:
            # Strip extra quotes if present
            cleaned_row = [field.strip('"') for field in row]
            writer.writerow(cleaned_row)
    print(f"[+] Saved CSV metadata to {csv_path}")


def extract_zip(zip_path: Path, extract_to: Path):
    """Extract zip archive into destination directory."""
    print(f"[*] Extracting {zip_path.name} to {extract_to}...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        total_files = len(zip_ref.namelist())
        extracted = 0
        for member in zip_ref.namelist():
            # Skip subdirectories, extract flat to target
            filename = Path(member).name
            if filename:
                target_path = extract_to / filename
                with zip_ref.open(member) as source, open(target_path, "wb") as target:
                    target.write(source.read())
            extracted += 1
            if extracted % 500 == 0 or extracted == total_files:
                sys.stdout.write(f"\r    -> Extracted {extracted}/{total_files} files...")
                sys.stdout.flush()
    print("\n[+] Extraction finished.")


def main():
    parser = argparse.ArgumentParser(description="HAM10000 Dataset Download & Preparation Helper")
    parser.add_argument("--check", action="store_true", help="Check status of existing raw dataset files")
    parser.add_argument("--manual", action="store_true", help="Display manual download instructions")
    parser.add_argument("--download-metadata", action="store_true", help="Download official metadata file (~830 KB)")
    parser.add_argument("--download-all", action="store_true", help="Download full dataset archives (~2.77 GB)")
    parser.add_argument("--confirm", action="store_true", help="Confirm download without interactive prompt")
    args = parser.parse_args()

    if args.check:
        check_existing_files()
        return

    if args.manual:
        print_manual_instructions()
        return

    if args.download_metadata:
        tab_path = RAW_METADATA_DIR / "HAM10000_metadata.tab"
        csv_path = RAW_METADATA_DIR / "HAM10000_metadata.csv"
        download_file(DATAVERSE_FILES["metadata"], tab_path)
        convert_tab_to_csv(tab_path, csv_path)
        check_existing_files()
        return

    if args.download_all:
        if not args.confirm:
            print("WARNING: Downloading the complete HAM10000 dataset will consume ~2.77 GB of bandwidth and ~3.5 GB of disk space.")
            resp = input("Are you sure you want to proceed? [y/N]: ").strip().lower()
            if resp not in ["y", "yes"]:
                print("Download cancelled.")
                return

        # 1. Download metadata
        tab_path = RAW_METADATA_DIR / "HAM10000_metadata.tab"
        csv_path = RAW_METADATA_DIR / "HAM10000_metadata.csv"
        download_file(DATAVERSE_FILES["metadata"], tab_path)
        convert_tab_to_csv(tab_path, csv_path)

        # 2. Download Part 1
        zip1_path = RAW_IMAGES_DIR / "HAM10000_images_part_1.zip"
        download_file(DATAVERSE_FILES["images_part_1"], zip1_path)
        extract_zip(zip1_path, RAW_IMAGES_DIR)
        try:
            zip1_path.unlink()
        except Exception:
            pass

        # 3. Download Part 2
        zip2_path = RAW_IMAGES_DIR / "HAM10000_images_part_2.zip"
        download_file(DATAVERSE_FILES["images_part_2"], zip2_path)
        extract_zip(zip2_path, RAW_IMAGES_DIR)
        try:
            zip2_path.unlink()
        except Exception:
            pass

        print("\n[+] Full HAM10000 dataset downloaded and extracted successfully!")
        check_existing_files()
        return

    # Default: show help & status
    print_manual_instructions()
    check_existing_files()


if __name__ == "__main__":
    main()

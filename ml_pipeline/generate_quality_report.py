import csv
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "backend"))

from app.services.preprocessing import run_preprocessing_pipeline

INPUT_DIR = BASE / "sample_data" / "images"
OUTPUT_DIR = BASE / "milestone2_test_output"
OUTPUT_DIR.mkdir(exist_ok=True)

rows = []

for path in sorted(INPUT_DIR.glob("*.png")):
    if path.name.startswith("processed_"):
        continue

    try:
        result = run_preprocessing_pipeline(
            path.read_bytes(), filename=path.name
        )
        row = {"filename": path.name}
        row.update(result["quality_metrics"])
        rows.append(row)
        print(path.name, "->", row.get("quality_status"))

    except Exception as error:
        rows.append({"filename": path.name, "error": str(error)})
        print("Error:", path.name, error)

if rows:
    fields = list(dict.fromkeys(
        key for row in rows for key in row
    ))
    report = OUTPUT_DIR / "image_quality_report.csv"

    with open(report, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print("\nReport saved:", report)
    print("Total images:", len(rows))

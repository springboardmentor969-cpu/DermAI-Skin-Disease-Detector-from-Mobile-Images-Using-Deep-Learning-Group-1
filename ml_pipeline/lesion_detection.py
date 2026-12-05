
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "sample_data" / "images"
OUTPUT_DIR = BASE_DIR / "milestone2_test_output" / "lesion_detection"
REPORT_PATH = BASE_DIR / "milestone2_test_output" / "lesion_detection_report.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image_files = [
    p for p in INPUT_DIR.glob("*")
    if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    and not p.name.startswith("processed_")
]

report = []

print("DERMAI - LESION CANDIDATE REGION DETECTION")
print("Images found:", len(image_files))

for path in image_files:
    try:
        image = cv2.imread(str(path))

        if image is None:
            raise ValueError("Could not read image")

        height, width = image.shape[:2]

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)

        # Adaptive threshold creates candidate dark regions
        mask = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31, 5
        )

        # Remove small noise and join nearby pixels
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, kernel
        )
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, kernel
        )

        count, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(mask, 8)
        )

        candidates = []

        for i in range(1, count):
            x, y, w, h, area = stats[i]

            # Ignore tiny noise and regions covering almost the whole image
            if area >= 100 and area <= 0.35 * height * width:
                candidates.append((area, x, y, w, h))

        result = image.copy()

        if candidates:
            area, x, y, w, h = max(candidates, key=lambda item: item[0])

            cv2.rectangle(
                result, (x, y), (x + w, y + h),
                (0, 255, 255), 2
            )

            cv2.putText(
                result, "Candidate region",
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 255), 1
            )

            detected = 1
            x1, y1, x2, y2 = x, y, x + w, y + h
        else:
            detected = 0
            x1 = y1 = x2 = y2 = 0
            area = 0

        output_path = OUTPUT_DIR / f"{path.stem}_detected.jpg"
        cv2.imwrite(str(output_path), result)

        report.append([
            path.name, detected, x1, y1, x2, y2, area
        ])

        print(path.name, "-> Candidate found:", detected)

    except Exception as error:
        print("Error:", path.name, error)
        report.append([path.name, "Error", "", "", "", "", str(error)])

with open(REPORT_PATH, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow([
        "Image", "Region_Proposal",
        "X1", "Y1", "X2", "Y2", "Area"
    ])
    writer.writerows(report)

print("\nCANDIDATE REGION DETECTION COMPLETED")
print("Total images:", len(image_files))
print("Report saved:", REPORT_PATH)
print("Images saved:", OUTPUT_DIR)

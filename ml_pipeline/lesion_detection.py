
import csv
from pathlib import Path

import cv2
import numpy as np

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

print("DERMAI - IMPROVED LESION CANDIDATE DETECTION")
print("Images found:", len(image_files))

for path in image_files:
    try:
        image = cv2.imread(str(path))

        if image is None:
            raise ValueError("Could not read image")

        height, width = image.shape[:2]

        # Smooth the image to reduce thin hair artifacts
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        smooth = cv2.GaussianBlur(gray, (11, 11), 0)

        # Estimate surrounding skin brightness using image borders
        border = np.concatenate([
            smooth[:int(height * 0.12), :].ravel(),
            smooth[-int(height * 0.12):, :].ravel(),
            smooth[:, :int(width * 0.12)].ravel(),
            smooth[:, -int(width * 0.12):].ravel()
        ])

        background_level = float(np.median(border))
        threshold = background_level - max(10, background_level * 0.12)

        # Identify darker-than-background regions
        mask = (smooth < threshold).astype(np.uint8) * 255

        # Keep the central region to reduce edge and hair artifacts
        central_mask = np.zeros_like(mask)
        x_start = int(width * 0.15)
        x_end = int(width * 0.85)
        y_start = int(height * 0.15)
        y_end = int(height * 0.85)

        central_mask[y_start:y_end, x_start:x_end] = 255
        mask = cv2.bitwise_and(mask, central_mask)

        # Remove thin structures and join nearby lesion pixels
        open_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (7, 7)
        )
        close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (17, 17)
        )

        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, open_kernel
        )
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, close_kernel
        )

        count, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(mask, 8)
        )

        candidates = []

        for i in range(1, count):
            x, y, w, h, area = stats[i]

            if area < 100 or area > 0.25 * height * width:
                continue

            cx, cy = centroids[i]

            # Prefer candidates closer to the image centre
            distance = np.sqrt(
                ((cx - width / 2) / width) ** 2
                + ((cy - height / 2) / height) ** 2
            )

            score = area / (1 + 5 * distance)

            candidates.append((score, x, y, w, h, area))

        result = image.copy()

        if candidates:
            score, x, y, w, h, area = max(
                candidates, key=lambda item: item[0]
            )

            cv2.rectangle(
                result,
                (x, y),
                (x + w, y + h),
                (0, 255, 255),
                2
            )

            cv2.putText(
                result,
                "Candidate region",
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1
            )

            detected = 1
            x1, y1, x2, y2 = x, y, x + w, y + h

        else:
            detected = 0
            x1 = y1 = x2 = y2 = area = 0

        output_path = OUTPUT_DIR / f"{path.stem}_detected.jpg"
        cv2.imwrite(str(output_path), result)

        report.append([
            path.name, detected, x1, y1, x2, y2, area
        ])

        print(path.name, "-> Candidate found:", detected)

    except Exception as error:
        print("Error:", path.name, error)
        report.append([
            path.name, "Error", "", "", "", "", str(error)
        ])

with open(REPORT_PATH, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow([
        "Image", "Region_Proposal",
        "X1", "Y1", "X2", "Y2", "Area"
    ])
    writer.writerows(report)

print("\nIMPROVED CANDIDATE DETECTION COMPLETED")
print("Total images:", len(image_files))
print("Report saved:", REPORT_PATH)
print("Images saved:", OUTPUT_DIR)

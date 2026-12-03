from pathlib import Path
import csv
import cv2
import numpy as np

from lesion import detect_lesion, overlay

files = sorted(Path("../demo_images").glob("*.jpg"))
Path("lesion_out").mkdir(exist_ok=True)
tiles, found = [], 0
for f in files:
    img = cv2.imread(str(f))
    res = detect_lesion(img)
    found += int(res["found"])
    out = overlay(img, res)
    cv2.imwrite(f"lesion_out/{f.stem}_overlay.jpg", out)
    tile = cv2.resize(out, (240, 180))
    cv2.putText(tile, f.stem[:22], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (255, 255, 255), 1, cv2.LINE_AA)
    tiles.append(tile)
    print(f"{f.name:34s} {'found' if res['found'] else 'NOT FOUND':10s} {res['area_fraction']}")

while len(tiles) % 4:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
cv2.imwrite("lesion_sheet.jpg", np.vstack(rows))
print(f"\nfound {found} of {len(files)}  ->  open lesion_sheet.jpg and count the correct outlines")
with open("lesion_report.csv", "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Image",
        "Found",
        "Area Fraction",
        "Manual Status"
    ])

    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            continue

        result = detect_lesion(img)

        writer.writerow([
            f.name,
            result["found"],
            result["area_fraction"],
            ""
        ])

print("Evaluation report saved: lesion_report.csv")
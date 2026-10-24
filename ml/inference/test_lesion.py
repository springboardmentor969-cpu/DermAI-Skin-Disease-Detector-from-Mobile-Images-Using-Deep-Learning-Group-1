from pathlib import Path

import cv2

from lesion import detect_lesion, overlay

files = sorted(Path("../demo_images").glob("*.jpg"))
Path("lesion_out").mkdir(exist_ok=True)
for f in files:
    img = cv2.imread(str(f))
    res = detect_lesion(img)
    cv2.imwrite(f"lesion_out/{f.stem}_overlay.jpg", overlay(img, res))
    print(f.name, "found" if res["found"] else "NOT FOUND", res["area_fraction"])
import numpy as np

tiles = [cv2.resize(cv2.imread(str(p)), (240, 180))
         for p in sorted(Path("lesion_out").glob("*_overlay.jpg"))]
while len(tiles) % 4:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
cv2.imwrite("lesion_sheet.jpg", np.vstack(rows))
print("saved lesion_sheet.jpg")
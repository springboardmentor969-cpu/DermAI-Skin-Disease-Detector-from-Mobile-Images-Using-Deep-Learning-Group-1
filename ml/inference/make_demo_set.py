import shutil
from pathlib import Path

import pandas as pd

df = pd.read_csv("../splits/test.csv")
out = Path("../demo_images")
out.mkdir(exist_ok=True)
folders = [Path("../data/ham10000/HAM10000_images_part_1"),
           Path("../data/ham10000/HAM10000_images_part_2")]

for dx, group in df.groupby("dx"):
    for image_id in group.sample(3, random_state=1)["image_id"]:
        for f in folders:
            src = f / f"{image_id}.jpg"
            if src.exists():
                shutil.copy(src, out / f"{dx}_{image_id}.jpg")
                break
print("done:", len(list(out.glob('*.jpg'))), "images in", out.resolve())
import cv2
import numpy as np
import pandas as pd

from quality import assess_quality

df = pd.read_csv("../data/train.csv").sample(200, random_state=0)
folders = ["../data/ham10000/HAM10000_images_part_1",
           "../data/ham10000/HAM10000_images_part_2"]


def load(image_id):
    for f in folders:
        img = cv2.imread(f"{f}/{image_id}.jpg")
        if img is not None:
            return img


blur, bright, contrast, blur_of_blurred = [], [], [], []
for image_id in df["image_id"]:
    img = load(image_id)
    q = assess_quality(img)
    blur.append(q["blur"])
    bright.append(q["brightness"])
    contrast.append(q["contrast"])
    blur_of_blurred.append(assess_quality(cv2.GaussianBlur(img, (31, 31), 0))["blur"])

for name, vals in [("blur", blur), ("brightness", bright), ("contrast", contrast)]:
    p = np.percentile(vals, [1, 5, 10, 50, 90, 99])
    print(f"{name:10s} p1={p[0]:.1f} p5={p[1]:.1f} p10={p[2]:.1f} "
          f"median={p[3]:.1f} p90={p[4]:.1f} p99={p[5]:.1f}")
print("blurred copies: max blur =", round(max(blur_of_blurred), 1))
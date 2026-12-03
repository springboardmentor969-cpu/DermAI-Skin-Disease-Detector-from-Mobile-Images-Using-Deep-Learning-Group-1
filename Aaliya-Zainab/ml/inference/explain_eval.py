from pathlib import Path

import cv2
import numpy as np

from explain import gradcam_overlay
from lesion import detect_lesion
from predict import CLASSES

files = sorted(Path("../demo_images").glob("*.jpg"))
Path("explain_out").mkdir(exist_ok=True)
overlaps, stabilities = [], []
for f in files:
    img = cv2.imread(str(f))
    r = gradcam_overlay(img)
    if r is None:
        print("Grad-CAM is not available for the current CNN members")
        break
    overlay, cam, cls = r
    cv2.imwrite(f"explain_out/{f.stem}_cam.jpg", cv2.hconcat([img, overlay]))

    res = detect_lesion(img)          # overlap: share of the hottest 20% inside the lesion mask
    ov = None
    if res["found"]:
        hot = cam >= np.percentile(cam, 80)
        ov = float((hot & (res["mask"] > 0)).sum() / max(hot.sum(), 1))
        overlaps.append(ov)

    cam2 = gradcam_overlay(cv2.convertScaleAbs(img, alpha=1.05, beta=3),
                           class_idx=CLASSES.index(cls))[1]
    stab = float(np.corrcoef(cam.ravel(), cam2.ravel())[0, 1])
    stabilities.append(stab)
    print(f"{f.name:32s} pred {cls:6s} overlap {('%.2f' % ov) if ov is not None else 'n/a':>5s} stability {stab:.2f}")

if overlaps:
    print(f"\nMean lesion-region overlap: {np.mean(overlaps):.2f}  (n={len(overlaps)})")
if stabilities:
    print(f"Mean explanation stability: {np.mean(stabilities):.2f}  (n={len(stabilities)})")
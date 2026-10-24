import cv2
import numpy as np


def detect_lesion(image_bgr, margin=0.15):
    """Baseline lesion detector: Otsu threshold + largest central contour.
    Contours touching the image border are ignored (vignette / shadow)."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (11, 11), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cx, cy = w / 2, h / 2
    best, best_score = None, -1.0
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.01 * h * w or area > 0.9 * h * w:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
            continue  # touches the border: probably vignette or shadow
        m = cv2.moments(c)
        if m["m00"] == 0:
            continue
        mx, my = m["m10"] / m["m00"], m["m01"] / m["m00"]
        dist = np.hypot(mx - cx, my - cy) / np.hypot(cx, cy)
        score = area * (1 - dist)  # large and close to the centre
        if score > best_score:
            best, best_score = c, score

    if best is None:
        return {"found": False, "mask": np.zeros((h, w), np.uint8),
                "box": (0, 0, w, h), "roi": image_bgr, "area_fraction": 0.0}

    mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(mask, [best], -1, 255, thickness=cv2.FILLED)
    x, y, bw, bh = cv2.boundingRect(best)
    mx, my = int(bw * margin), int(bh * margin)
    x0, y0 = max(x - mx, 0), max(y - my, 0)
    x1, y1 = min(x + bw + mx, w), min(y + bh + my, h)
    return {"found": True, "mask": mask, "box": (x0, y0, x1, y1),
            "roi": image_bgr[y0:y1, x0:x1],
            "area_fraction": round(float(mask.sum() / 255) / (h * w), 3)}


def overlay(image_bgr, result):
    out = image_bgr.copy()
    contours, _ = cv2.findContours(result["mask"], cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 255, 0), 3)
    x0, y0, x1, y1 = result["box"]
    cv2.rectangle(out, (x0, y0), (x1, y1), (255, 0, 0), 2)
    return out
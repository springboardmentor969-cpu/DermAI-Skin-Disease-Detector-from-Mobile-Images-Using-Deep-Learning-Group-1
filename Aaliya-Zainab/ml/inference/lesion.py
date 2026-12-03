import cv2
import numpy as np


def remove_hair(image_bgr):
    """Hair/artifact reduction (DullRazor style): find thin dark lines with a
    black-hat filter and fill them in from the surrounding skin."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    black = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    _, hair = cv2.threshold(black, 12, 255, cv2.THRESH_BINARY)
    hair = cv2.dilate(hair, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return cv2.inpaint(image_bgr, hair, 3, cv2.INPAINT_TELEA)


def _valid_region(gray):
    """Everything except the black circular vignette of dermoscopy images."""
    valid = (cv2.GaussianBlur(gray, (9, 9), 0) > 35).astype(np.uint8)
    valid = cv2.morphologyEx(valid, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(valid)
    if n > 1:
        valid = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return cv2.erode(valid, np.ones((9, 9), np.uint8))


def _candidates(lab, valid):
    """Three ways of separating the lesion from the surrounding skin."""
    v = valid > 0
    L = cv2.GaussianBlur(lab[:, :, 0], (9, 9), 0)
    out = []

    def otsu(channel, invert):
        channel = np.clip(channel, 0, 255).astype(np.uint8)
        vals = channel[v].reshape(-1, 1)
        thr, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = (channel < thr) if invert else (channel >= thr)
        return (m & v).astype(np.uint8)

    out.append(otsu(L, True))                       # darker than the skin

    # colour distance from the skin colour, estimated on the outer ring of the valid area
    dist = cv2.distanceTransform(valid, cv2.DIST_L2, 5)
    ring = v & (dist > 0) & (dist < max(dist.max() * 0.25, 6))
    skin = np.median(lab[ring].reshape(-1, 3), axis=0) if ring.sum() > 50 else \
        np.median(lab[v].reshape(-1, 3), axis=0)
    d = np.linalg.norm(cv2.GaussianBlur(lab, (9, 9), 0) - skin, axis=2)
    d8 = np.clip(d * 4, 0, 255).astype(np.uint8)
    out.append(otsu(d8, False))                     # differs in colour from the skin

    a = cv2.GaussianBlur(lab[:, :, 1], (9, 9), 0)
    out.append(otsu(a, False))                      # redder than the skin
    return out


def _clean(mask):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)   # fill holes
    return filled


def detect_lesion(image_bgr, margin=0.15):
    """Baseline lesion detector (no training): hair removal, vignette removal and
    three colour-based segmentations; the best-scoring blob wins."""
    h, w = image_bgr.shape[:2]
    scale = 320.0 / max(h, w)
    small = cv2.resize(image_bgr, (int(w * scale), int(h * scale))) if scale < 1 else image_bgr
    sh, sw = small.shape[:2]

    clean = remove_hair(small)
    gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(clean, cv2.COLOR_BGR2LAB).astype(np.float32)
    valid = _valid_region(gray)
    valid_area = float(valid.sum())
    if valid_area < 0.2 * sh * sw:
        valid = np.ones((sh, sw), np.uint8)
        valid_area = float(sh * sw)
    ys, xs = np.nonzero(valid)
    cx, cy = xs.mean(), ys.mean()
    radius = max(np.hypot(xs.max() - xs.min(), ys.max() - ys.min()) / 2, 1)

    best, best_score = None, 0.0
    for cand in _candidates(lab, valid):
        mask = _clean(cand)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            frac = area / valid_area
            if frac < 0.015 or frac > 0.92:
                continue
            m = cv2.moments(c)
            if m["m00"] == 0:
                continue
            mx, my = m["m10"] / m["m00"], m["m01"] / m["m00"]
            dist = np.hypot(mx - cx, my - cy) / radius
            hull = cv2.contourArea(cv2.convexHull(c))
            solidity = area / hull if hull > 0 else 0
            if solidity < 0.5:
                continue
            blob = np.zeros((sh, sw), np.uint8)
            cv2.drawContours(blob, [c], -1, 1, thickness=cv2.FILLED)
            edge = cv2.morphologyEx(valid, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0
            contact = float((edge & (blob > 0)).sum()) / max(float(edge.sum()), 1.0)
            if dist > 0.6 or contact > 0.45:
                continue
            score = (frac ** 0.5) * (1 - dist) * solidity * (1 - contact)
            if score > best_score:
                best, best_score = c, score

    if best is None:
        return {"found": False, "mask": np.zeros((h, w), np.uint8),
                "box": (0, 0, w, h), "roi": image_bgr, "area_fraction": 0.0}

    small_mask = np.zeros((sh, sw), np.uint8)
    cv2.drawContours(small_mask, [best], -1, 255, thickness=cv2.FILLED)
    mask = cv2.resize(small_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
    mx_, my_ = int(bw * margin), int(bh * margin)
    x0, y0 = max(x - mx_, 0), max(y - my_, 0)
    x1, y1 = min(x + bw + mx_, w), min(y + bh + my_, h)
    return {"found": True, "mask": mask, "box": (x0, y0, x1, y1),
            "roi": image_bgr[y0:y1, x0:x1],
            "area_fraction": round(float((mask > 0).sum()) / (h * w), 3)}


def overlay(image_bgr, result):
    out = image_bgr.copy()
    contours, _ = cv2.findContours(result["mask"], cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 255, 0), 3)
    x0, y0, x1, y1 = result["box"]
    cv2.rectangle(out, (x0, y0), (x1, y1), (255, 0, 0), 2)
    return out
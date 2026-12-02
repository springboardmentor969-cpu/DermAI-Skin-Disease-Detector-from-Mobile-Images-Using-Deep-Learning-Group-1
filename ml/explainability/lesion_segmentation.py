"""Skin lesion segmentation, ROI visualization, and clinical screening rules.

Uses pure NumPy, SciPy (ndimage), and Pillow so it works cleanly without OpenCV
or scikit-image dependencies.
"""

import base64
import io
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance
from scipy import ndimage


def _pil_to_data_url(pil_img: Image.Image, quality: int = 88) -> str:
    """Encode a PIL image as a base64 JPEG data URL."""
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=quality)
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def _otsu_threshold(values: np.ndarray) -> float:
    """Compute optimal binary threshold using Otsu's variance maximization."""
    if values.size == 0:
        return 0.5
    vmin, vmax = float(values.min()), float(values.max())
    if vmax - vmin < 1e-6:
        return vmin + 0.5
    hist, bin_edges = np.histogram(values, bins=256, range=(vmin, vmax))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return (vmin + vmax) * 0.5

    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    weight1 = np.cumsum(hist)
    weight2 = np.cumsum(hist[::-1])[::-1]

    # Avoid division by zero
    mean1 = np.cumsum(hist * bin_centers) / np.maximum(weight1, 1e-8)
    mean2 = (np.cumsum((hist * bin_centers)[::-1]) / np.maximum(weight2[::-1], 1e-8))[::-1]

    between_var = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    best_idx = int(np.argmax(between_var))
    return float(bin_centers[best_idx])


def segment_skin_lesion(
    pil_rgb: Image.Image,
    work_size: int = 256
) -> Tuple[np.ndarray, Dict]:
    """Segment the primary skin lesion from surrounding healthy skin.

    Combines background skin color distance and luminance salience with
    border-excluded Otsu thresholding and morphological cleanup.

    Returns:
    - mask_full: Boolean numpy array [H, W] matching `pil_rgb.size` (height, width)
    - morphology: Dict of geometric & chromatic features for clinical review rules
    """
    orig_w, orig_h = pil_rgb.size
    small = pil_rgb.convert("RGB").resize((work_size, work_size), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32) / 255.0  # [S, S, 3]

    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # Mask out black dermoscope vignetting corners if present
    valid_pixels = lum > 0.08

    # Estimate healthy surrounding skin color from outer 12% perimeter ring
    border_band = max(4, int(work_size * 0.12))
    outer_ring = np.zeros((work_size, work_size), dtype=bool)
    outer_ring[:border_band, :] = True
    outer_ring[-border_band:, :] = True
    outer_ring[:, :border_band] = True
    outer_ring[:, -border_band:] = True
    ring_valid = outer_ring & valid_pixels

    if np.sum(ring_valid) >= 32:
        bg_rgb = np.median(arr[ring_valid], axis=0)
        bg_lum = float(np.median(lum[ring_valid]))
    elif np.any(valid_pixels):
        bright_thresh = np.percentile(lum[valid_pixels], 70)
        bright_mask = valid_pixels & (lum >= bright_thresh)
        bg_rgb = np.median(arr[bright_mask], axis=0)
        bg_lum = float(np.median(lum[bright_mask]))
    else:
        bg_rgb = np.array([0.7, 0.6, 0.6], dtype=np.float32)
        bg_lum = 0.65

    # Salience: chromatic distance from healthy skin + relative darkness
    color_dist = np.linalg.norm(arr - bg_rgb.reshape(1, 1, 3), axis=2)
    darkness = np.maximum(0.0, bg_lum - lum)
    salience = 0.65 * color_dist + 0.85 * darkness
    salience = ndimage.gaussian_filter(salience, sigma=2.2)
    salience = np.where(valid_pixels, salience, 0.0)

    # Center prior softly favors lesions away from extreme corners
    yy, xx = np.ogrid[:work_size, :work_size]
    cy, cx = work_size / 2.0, work_size / 2.0
    dist_center = np.sqrt(((yy - cy) / (work_size * 0.5)) ** 2 + ((xx - cx) / (work_size * 0.5)) ** 2)
    center_weight = np.clip(1.12 - 0.35 * dist_center, 0.45, 1.12)
    weighted_salience = salience * center_weight

    # Otsu threshold on valid interior pixels
    thresh = _otsu_threshold(weighted_salience[valid_pixels])
    raw_mask = (weighted_salience >= thresh) & valid_pixels

    # Morphological cleanup: remove tiny specks, close gaps, fill holes
    struct = ndimage.generate_binary_structure(2, 1)
    mask = ndimage.binary_opening(raw_mask, structure=struct, iterations=2)
    mask = ndimage.binary_closing(mask, structure=struct, iterations=3)
    mask = ndimage.binary_fill_holes(mask)

    # Keep the best-centered substantial connected component
    labeled, num_features = ndimage.label(mask)
    selected_mask = np.zeros_like(mask, dtype=bool)
    if num_features > 0:
        best_score = -1.0
        for comp_id in range(1, num_features + 1):
            comp = labeled == comp_id
            area = int(comp.sum())
            if area < (work_size * work_size * 0.008):
                continue
            mean_cw = float(np.mean(center_weight[comp]))
            score = area * (mean_cw ** 2)
            if score > best_score:
                best_score = score
                selected_mask = comp

    area_frac = float(selected_mask.mean())
    # Graceful fallback if mask collapsed or swallowed nearly the whole frame
    if area_frac < 0.015 or area_frac > 0.88:
        top_pct = np.percentile(weighted_salience[valid_pixels], 75) if np.any(valid_pixels) else 0.5
        fallback = (weighted_salience >= top_pct) & valid_pixels
        fallback = ndimage.binary_fill_holes(ndimage.binary_closing(fallback, structure=struct, iterations=2))
        selected_mask = fallback if fallback.mean() >= 0.015 else (dist_center <= 0.45)

    # Extract morphology metrics on work_size mask
    ys, xs = np.where(selected_mask)
    if len(ys) > 0:
        ymin_s, ymax_s = int(ys.min()), int(ys.max())
        xmin_s, xmax_s = int(xs.min()), int(xs.max())
        area_px = float(selected_mask.sum())
        eroded = ndimage.binary_erosion(selected_mask, structure=struct, iterations=1)
        perimeter_px = float(np.sum(selected_mask ^ eroded))
        circularity = float(min(1.0, (4.0 * np.pi * area_px) / max(perimeter_px ** 2, 1.0)))

        # Asymmetry around bounding box center
        crop_m = selected_mask[ymin_s:ymax_s + 1, xmin_s:xmax_s + 1]
        h_flip_diff = np.mean(crop_m != np.fliplr(crop_m))
        v_flip_diff = np.mean(crop_m != np.flipud(crop_m))
        asymmetry_score = float(0.5 * (h_flip_diff + v_flip_diff))

        # Chromatic variance inside lesion
        lesion_pixels = arr[selected_mask]
        color_variance = float(np.mean(np.std(lesion_pixels, axis=0))) if len(lesion_pixels) > 0 else 0.0
    else:
        ymin_s, ymax_s, xmin_s, xmax_s = 32, work_size - 32, 32, work_size - 32
        circularity = 0.75
        asymmetry_score = 0.15
        color_variance = 0.08

    # Resize mask back to original dimensions
    mask_u8 = (selected_mask.astype(np.uint8) * 255)
    mask_pil = Image.fromarray(mask_u8, mode="L").resize((orig_w, orig_h), resample=Image.Resampling.NEAREST)
    mask_full = np.asarray(mask_pil) > 127

    # Map bounding box back to original image coordinates
    scale_x = orig_w / float(work_size)
    scale_y = orig_h / float(work_size)
    bbox = [
        max(0, int(xmin_s * scale_x)),
        max(0, int(ymin_s * scale_y)),
        min(orig_w - 1, int(xmax_s * scale_x)),
        min(orig_h - 1, int(ymax_s * scale_y)),
    ]

    morphology = {
        "area_ratio": round(float(selected_mask.mean()), 4),
        "circularity": round(circularity, 3),
        "asymmetry_score": round(asymmetry_score, 3),
        "color_variance": round(color_variance, 4),
        "bbox": bbox,
    }
    return mask_full, morphology


def analyze_lesion_visuals(
    pil_rgb: Image.Image,
    target_size: Tuple[int, int] = (224, 224)
) -> Dict:
    """Produce preprocessed preview, binary lesion mask, contour overlay, and ROI crop."""
    rgb_img = pil_rgb.convert("RGB")
    orig_w, orig_h = rgb_img.size

    mask_full, morphology = segment_skin_lesion(rgb_img)

    # 1. Preprocessed image (224x224 RGB with mild contrast standardization matching model input)
    preprocessed_pil = rgb_img.resize(target_size, resample=Image.Resampling.BILINEAR)
    preprocessed_pil = ImageEnhance.Contrast(preprocessed_pil).enhance(1.06)
    preprocessed_base64 = _pil_to_data_url(preprocessed_pil, quality=90)

    # 2. Binary lesion mask (pure white lesion on black background)
    mask_u8 = (mask_full.astype(np.uint8) * 255)
    mask_pil = Image.fromarray(mask_u8, mode="L").convert("RGB")
    lesion_mask_base64 = _pil_to_data_url(mask_pil, quality=90)

    # 3. Contour + ROI bounding box overlay ("Area our system looked at")
    struct = ndimage.generate_binary_structure(2, 1)
    stroke_iters = max(2, int(round(min(orig_w, orig_h) / 140)))
    eroded = ndimage.binary_erosion(mask_full, structure=struct, iterations=stroke_iters)
    contour = mask_full ^ eroded

    overlay_arr = np.asarray(rgb_img, dtype=np.uint8).copy()
    # Crisp bright green lesion contour (#22c55e)
    overlay_arr[contour] = [34, 211, 78]
    overlay_pil = Image.fromarray(overlay_arr)

    # Draw subtle indigo/blue ROI bounding box with small padding
    xmin, ymin, xmax, ymax = morphology["bbox"]
    pad_x = max(4, int((xmax - xmin) * 0.06))
    pad_y = max(4, int((ymax - ymin) * 0.06))
    bx0 = max(2, xmin - pad_x)
    by0 = max(2, ymin - pad_y)
    bx1 = min(orig_w - 3, xmax + pad_x)
    by1 = min(orig_h - 3, ymax + pad_y)

    draw = ImageDraw.Draw(overlay_pil)
    box_width = max(2, int(round(min(orig_w, orig_h) / 180)))
    draw.rectangle([bx0, by0, bx1, by1], outline=(79, 70, 229), width=box_width)

    lesion_overlay_base64 = _pil_to_data_url(overlay_pil, quality=90)

    # 4. ROI crop for lesion-focused TTA view
    crop_pad_x = max(12, int((xmax - xmin) * 0.18))
    crop_pad_y = max(12, int((ymax - ymin) * 0.18))
    cx0 = max(0, xmin - crop_pad_x)
    cy0 = max(0, ymin - crop_pad_y)
    cx1 = min(orig_w, xmax + crop_pad_x)
    cy1 = min(orig_h, ymax + crop_pad_y)
    if (cx1 - cx0) >= 48 and (cy1 - cy0) >= 48:
        lesion_crop = rgb_img.crop((cx0, cy0, cx1, cy1))
    else:
        lesion_crop = rgb_img

    return {
        "preprocessed_base64": preprocessed_base64,
        "lesion_mask_base64": lesion_mask_base64,
        "lesion_overlay_base64": lesion_overlay_base64,
        "lesion_crop": lesion_crop,
        "morphology": morphology,
    }


def evaluate_clinical_review(
    predicted_class: str,
    confidence_score: float,
    class_probabilities: Dict[str, float],
    quality_status: str,
    morphology: Optional[Dict] = None,
) -> Dict:
    """Evaluate screening triggers for the Clinical Review callout."""
    triggers: List[str] = []

    high_risk_classes = {"mel", "bcc", "akiec"}
    mel_prob = float(class_probabilities.get("mel", 0.0))
    bcc_prob = float(class_probabilities.get("bcc", 0.0))
    akiec_prob = float(class_probabilities.get("akiec", 0.0))

    if predicted_class in high_risk_classes:
        triggers.append(
            f"Primary prediction ({predicted_class.upper()}) belongs to a higher-risk clinical category."
        )
    elif mel_prob >= 0.20:
        triggers.append(f"Elevated melanoma differential signal ({mel_prob * 100:.1f}%).")
    elif (bcc_prob + akiec_prob) >= 0.30:
        triggers.append("Elevated non-melanoma carcinoma differential signal.")

    if quality_status == "Review":
        triggers.append("Image quality flagged for review (blur, lighting, or framing).")

    if morphology:
        asymmetry = float(morphology.get("asymmetry_score", 0.0))
        circularity = float(morphology.get("circularity", 1.0))
        color_var = float(morphology.get("color_variance", 0.0))
        if asymmetry >= 0.36 and circularity <= 0.30:
            triggers.append("Marked morphological asymmetry and irregular border contour detected.")
        if color_var >= 0.19:
            triggers.append("High multi-tone color variation observed within lesion boundary.")

    flagged = len(triggers) > 0
    if flagged:
        summary = (
            " ".join(triggers)
            + " Please consult a qualified dermatologist for an in-person dermoscopic exam. "
            "This is a screening rule, not a diagnosis."
        )
    else:
        summary = (
            "None of our screening triggers fired. If the spot changes, bleeds, itches or worries you, "
            "please see a doctor anyway. This is a screening rule, not a diagnosis."
        )

    return {
        "flagged": flagged,
        "status_label": "flagged" if flagged else "not flagged",
        "summary": summary,
        "triggers": triggers,
    }

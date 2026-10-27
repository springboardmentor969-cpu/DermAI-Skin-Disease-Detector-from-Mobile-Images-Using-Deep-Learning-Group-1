import base64
import sys
from pathlib import Path

import cv2
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from . import models
from .auth import audit
from .cases import get_own_case
from .database import get_db
from .security import get_current_user

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "inference"))

router = APIRouter(prefix="/cases", tags=["analysis"])
DISCLAIMER = "AI-assisted analysis. Not a standalone medical diagnosis."


def _lesion_payload(img):
    """Baseline lesion detection result with an outlined preview image."""
    from lesion import detect_lesion, overlay

    res = detect_lesion(img)
    preview = overlay(img, res) if res["found"] else img
    h, w = preview.shape[:2]
    if w > 480:
        preview = cv2.resize(preview, (480, int(h * 480 / w)))
    ok, buf = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {"found": res["found"], "area_fraction": res["area_fraction"],
            "overlay_b64": base64.b64encode(buf.tobytes()).decode() if ok else None,
            "method": "baseline (Otsu threshold + contour)"}


@router.post("/{case_id}/analyze")
def analyze(case_id: int, db: Session = Depends(get_db),
            user: models.User = Depends(get_current_user)):
    from predict import predict  # imported here so the server starts quickly

    case = get_own_case(case_id, db, user)
    if not case.images:
        raise HTTPException(400, "Upload an image to this case first")
    image = case.images[-1]
    img = cv2.imread(image.path)
    if img is None:
        raise HTTPException(404, "Image file not found on disk")

    result = predict(img)
    lesion = _lesion_payload(img)

    analysis = models.Analysis(
        case_id=case.id, image_id=image.id,
        model_version=result["model_version"],
        predicted_class=result["predicted_class"],
        confidence=result["confidence"], top_n=result["top_n"],
        risk_category=result["risk_category"])
    db.add(analysis)
    db.commit()
    db.refresh(analysis)
    audit(db, user.id, "analyze", f"analysis {analysis.id} case {case.id}")
    return {"analysis_id": analysis.id, "image_id": image.id,
            "quality": image.quality_label, "disclaimer": DISCLAIMER,
            "lesion": lesion, **result}
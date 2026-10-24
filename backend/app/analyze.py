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
            "quality": image.quality_label, "disclaimer": DISCLAIMER, **result}
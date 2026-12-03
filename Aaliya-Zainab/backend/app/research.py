import csv
from pathlib import Path

from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from . import models
from .database import get_db
from .security import require_roles

ROOT = Path(__file__).resolve().parents[2]
router = APIRouter(prefix="/research", tags=["research"])
ALLOWED = (models.Role.researcher, models.Role.ml_engineer)
NAMES = {"akiec": "Actinic keratosis", "bcc": "Basal cell carcinoma",
         "bkl": "Benign keratosis", "df": "Dermatofibroma", "mel": "Melanoma",
         "nv": "Melanocytic nevus", "vasc": "Vascular lesion"}


def _read(name):
    path = ROOT / "docs" / name
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


@router.get("/models")
def model_tables(user: models.User = Depends(require_roles(*ALLOWED))):
    return {"summary": _read("model_comparison_val.csv"),
            "per_class": _read("per_class_recall_val.csv"),
            "note": "Validation set (1431 images). The test set has not been used."}


@router.get("/stats")
def stats(db: Session = Depends(get_db),
          user: models.User = Depends(require_roles(*ALLOWED))):
    A = models.Analysis
    dist = (db.query(A.predicted_class, func.count(A.id), func.avg(A.confidence))
            .group_by(A.predicted_class).all())
    risk = db.query(A.risk_category, func.count(A.id)).group_by(A.risk_category).all()
    review = db.query(A.review_status, func.count(A.id)).group_by(A.review_status).all()
    quality = (db.query(models.Image.quality_label, func.count(models.Image.id))
               .group_by(models.Image.quality_label).all())
    avg = db.query(func.avg(A.confidence)).scalar()
    return {
        "total_analyses": db.query(A).count(),
        "avg_confidence": round(float(avg), 3) if avg is not None else None,
        "distribution": [{"name": NAMES.get(c, c), "count": n,
                          "avg_confidence": round(float(a or 0), 3)} for c, n, a in dist],
        "risk": [{"name": r or "unknown", "count": n} for r, n in risk],
        "review": [{"name": r or "unknown", "count": n} for r, n in review],
        "quality": [{"name": q or "unchecked", "count": n} for q, n in quality],
    }
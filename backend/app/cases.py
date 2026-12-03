import sys
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy.orm import Session

from . import models
from .auth import audit
from .database import get_db
from .security import get_current_user

# make ml/inference importable from the backend
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "inference"))
from quality import assess_quality  # noqa: E402

router = APIRouter(prefix="/cases", tags=["cases"])

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
ALLOWED_TYPES = {"image/jpeg", "image/png"}
MAX_BYTES = 10 * 1024 * 1024
NAMES = {"akiec": "Actinic keratosis", "bcc": "Basal cell carcinoma",
         "bkl": "Benign keratosis", "df": "Dermatofibroma", "mel": "Melanoma",
         "nv": "Melanocytic nevus", "vasc": "Vascular lesion"}
RECORD_MSG = ("This case has been reviewed by a clinician and is kept as a "
              "medical record.")


class CaseCreate(BaseModel):
    patient_code: str
    age: Optional[int] = None
    gender: Optional[str] = None
    body_location: Optional[str] = None
    medical_history: Optional[str] = None
    allergies: Optional[str] = None
    clinical_notes: Optional[str] = None


class CasePatch(BaseModel):
    body_location: Optional[str] = None
    age: Optional[int] = None
    gender: Optional[str] = None
    medical_history: Optional[str] = None
    allergies: Optional[str] = None


def get_own_case(case_id: int, db: Session, user: models.User) -> models.Case:
    """Owner-only access (used for upload, analyze, edit and delete)."""
    case = db.get(models.Case, case_id)
    if case is None:
        raise HTTPException(404, "Case not found")
    if case.created_by != user.id:
        raise HTTPException(403, "Not your case")
    return case


def _is_reviewed(db: Session, case_id: int) -> bool:
    return db.query(models.Analysis).filter_by(
        case_id=case_id, review_status="reviewed").first() is not None


@router.post("", status_code=201)
def create_case(data: CaseCreate, db: Session = Depends(get_db),
                user: models.User = Depends(get_current_user)):
    patient = db.query(models.Patient).filter_by(patient_code=data.patient_code).first()
    if patient is not None and patient.created_by != user.id:
        raise HTTPException(409, "That patient code belongs to another user")
    fields = {"age": data.age, "gender": data.gender,
              "medical_history": data.medical_history,
              "allergies": data.allergies, "clinical_notes": data.clinical_notes}
    if patient is None:
        patient = models.Patient(patient_code=data.patient_code,
                                 created_by=user.id, **fields)
        db.add(patient)
        db.flush()
    else:
        for k, v in fields.items():
            if v not in (None, ""):
                setattr(patient, k, v)
    case = models.Case(patient_id=patient.id, created_by=user.id,
                       body_location=data.body_location)
    db.add(case)
    db.commit()
    db.refresh(case)
    audit(db, user.id, "create_case", f"case {case.id}")
    return {"id": case.id, "patient_id": patient.id, "status": case.status}


@router.get("")
def list_cases(db: Session = Depends(get_db),
               user: models.User = Depends(get_current_user)):
    rows = (db.query(models.Case).filter(models.Case.created_by == user.id)
            .order_by(models.Case.id.desc()).all())
    return [{"id": c.id, "patient_id": c.patient_id,
             "body_location": c.body_location, "status": c.status,
             "created_at": c.created_at, "images": len(c.images),
             "last_quality": c.images[-1].quality_label if c.images else None}
            for c in rows]


@router.get("/mine")
def my_cases(db: Session = Depends(get_db),
             user: models.User = Depends(get_current_user)):
    rows = (db.query(models.Case).filter(models.Case.created_by == user.id)
            .order_by(models.Case.id.desc()).all())
    out = []
    for c in rows:
        patient = db.get(models.Patient, c.patient_id) if c.patient_id else None
        image = c.images[-1] if c.images else None
        a = (db.query(models.Analysis).filter_by(case_id=c.id)
             .order_by(models.Analysis.id.desc()).first())
        out.append({
            "id": c.id, "body_location": c.body_location, "status": c.status,
            "created_at": c.created_at, "images": len(c.images),
            "image_id": image.id if image else None,
            "quality": image.quality_label if image else None,
            "patient": {"age": patient.age, "gender": patient.gender,
                        "medical_history": patient.medical_history,
                        "allergies": patient.allergies} if patient else None,
            "analysis": {
                "id": a.id, "predicted_class": a.predicted_class,
                "predicted_name": NAMES.get(a.predicted_class, a.predicted_class),
                "confidence": a.confidence, "top_n": a.top_n,
                "risk_category": a.risk_category, "model_version": a.model_version,
                "risk_reasons": a.risk_reasons,
                "review_status": a.review_status,
                "clinician_notes": a.clinician_notes,
                "created_at": a.created_at,
            } if a else None,
        })
    return out


@router.patch("/{case_id}")
def update_case(case_id: int, data: CasePatch, db: Session = Depends(get_db),
                user: models.User = Depends(get_current_user)):
    case = get_own_case(case_id, db, user)
    if _is_reviewed(db, case.id):
        raise HTTPException(409, RECORD_MSG)
    changes = data.model_dump(exclude_unset=True)
    if "body_location" in changes:
        case.body_location = changes.pop("body_location")
    patient = db.get(models.Patient, case.patient_id) if case.patient_id else None
    if patient is not None:
        for k, v in changes.items():
            setattr(patient, k, v)
    db.commit()
    audit(db, user.id, "update_case", f"case {case.id}")
    return {"updated": case.id}


@router.delete("/{case_id}")
def delete_case(case_id: int, db: Session = Depends(get_db),
                user: models.User = Depends(get_current_user)):
    case = get_own_case(case_id, db, user)
    if _is_reviewed(db, case.id):
        raise HTTPException(409, RECORD_MSG)
    for a in db.query(models.Analysis).filter_by(case_id=case.id).all():
        db.delete(a)
    for img in list(case.images):
        Path(img.path).unlink(missing_ok=True)
        db.delete(img)
    db.delete(case)
    db.commit()
    audit(db, user.id, "delete_case", f"case {case_id}")
    return {"deleted": case_id}


@router.post("/{case_id}/images", status_code=201)
async def upload_image(case_id: int, file: UploadFile = File(...),
                       db: Session = Depends(get_db),
                       user: models.User = Depends(get_current_user)):
    case = get_own_case(case_id, db, user)
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(400, "Only JPEG or PNG images are allowed")
    content = await file.read()
    if len(content) > MAX_BYTES:
        raise HTTPException(400, "File too large (max 10 MB)")

    img = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "File is not a readable image")
    quality = assess_quality(img)
    if quality["label"] == "poor":
        audit(db, user.id, "image_rejected", ", ".join(quality["problems"]))
        raise HTTPException(
            422, "Image rejected, please retake: " + ", ".join(quality["problems"]))

    ext = ".png" if file.content_type == "image/png" else ".jpg"
    saved = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    saved.write_bytes(content)
    image = models.Image(case_id=case.id, filename=file.filename or saved.name,
                         path=str(saved), quality_label=quality["label"])
    db.add(image)
    db.commit()
    db.refresh(image)
    audit(db, user.id, "upload_image", f"image {image.id} case {case.id}")
    return {"id": image.id, "case_id": case.id, "filename": image.filename,
            "quality": quality}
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


class CaseCreate(BaseModel):
    patient_code: str
    age: Optional[int] = None
    gender: Optional[str] = None
    body_location: Optional[str] = None
    medical_history: Optional[str] = None
    clinical_notes: Optional[str] = None


def get_own_case(case_id: int, db: Session, user: models.User) -> models.Case:
    case = db.get(models.Case, case_id)
    if case is None:
        raise HTTPException(404, "Case not found")
    if user.role == models.Role.patient and case.created_by != user.id:
        raise HTTPException(403, "Not your case")
    return case


@router.post("", status_code=201)
def create_case(data: CaseCreate, db: Session = Depends(get_db),
                user: models.User = Depends(get_current_user)):
    patient = db.query(models.Patient).filter_by(patient_code=data.patient_code).first()
    if patient is None:
        patient = models.Patient(patient_code=data.patient_code, age=data.age,
                                 gender=data.gender,
                                 medical_history=data.medical_history,
                                 clinical_notes=data.clinical_notes,
                                 created_by=user.id)
        db.add(patient)
        db.flush()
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
    q = db.query(models.Case)
    if user.role == models.Role.patient:
        q = q.filter(models.Case.created_by == user.id)
    return [{"id": c.id, "patient_id": c.patient_id,
             "body_location": c.body_location, "status": c.status,
             "created_at": c.created_at, "images": len(c.images),
             "last_quality": c.images[-1].quality_label if c.images else None}
            for c in q.order_by(models.Case.id.desc()).all()]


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
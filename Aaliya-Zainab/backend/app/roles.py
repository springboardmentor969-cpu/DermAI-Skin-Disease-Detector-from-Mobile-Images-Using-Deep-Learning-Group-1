import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import cv2
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from . import models
from .auth import audit
from .database import get_db
from .security import get_current_user, require_roles

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "inference"))

router = APIRouter(tags=["roles"])
CLINICIAN = (models.Role.clinician,)
REVIEW = ("High risk", "Requires clinical review")
NAMES = {"akiec": "Actinic keratosis", "bcc": "Basal cell carcinoma",
         "bkl": "Benign keratosis", "df": "Dermatofibroma", "mel": "Melanoma",
         "nv": "Melanocytic nevus", "vasc": "Vascular lesion"}


def check_access(case, user):
    """Medical data: the owner and approved clinicians only (not admin)."""
    if case is None:
        raise HTTPException(404, "Case not found")
    if case.created_by == user.id or user.role == models.Role.clinician:
        return
    raise HTTPException(403, "Not allowed to view this case")


def analysis_out(a, db):
    case = db.get(models.Case, a.case_id)
    patient = db.get(models.Patient, case.patient_id) if case and case.patient_id else None
    image = db.get(models.Image, a.image_id)
    return {
        "id": a.id, "case_id": a.case_id, "image_id": a.image_id,
        "predicted_class": a.predicted_class,
        "predicted_name": NAMES.get(a.predicted_class, a.predicted_class),
        "confidence": a.confidence, "top_n": a.top_n,
        "risk_category": a.risk_category, "model_version": a.model_version,
        "risk_reasons": a.risk_reasons,
        "created_at": a.created_at, "review_status": a.review_status,
        "clinician_notes": a.clinician_notes,
        "patient_code": patient.patient_code if patient else None,
        "age": patient.age if patient else None,
        "gender": patient.gender if patient else None,
        "medical_history": patient.medical_history if patient else None,
        "allergies": patient.allergies if patient else None,
        "body_location": case.body_location if case else None,
        "quality": image.quality_label if image else None,
    }


# ---------- shared: history, detail, images ----------

@router.get("/analyses/mine")
def my_analyses(db: Session = Depends(get_db),
                user: models.User = Depends(get_current_user)):
    rows = (db.query(models.Analysis).join(models.Case,
            models.Analysis.case_id == models.Case.id)
            .filter(models.Case.created_by == user.id)
            .order_by(models.Analysis.id.desc()).all())
    return [analysis_out(a, db) for a in rows]


@router.get("/analyses/{analysis_id}")
def analysis_detail(analysis_id: int, db: Session = Depends(get_db),
                    user: models.User = Depends(get_current_user)):
    a = db.get(models.Analysis, analysis_id)
    if a is None:
        raise HTTPException(404, "Analysis not found")
    case = db.get(models.Case, a.case_id)
    check_access(case, user)
    if case.created_by != user.id:      # a clinician opened someone else's case
        audit(db, user.id, "view_patient_case", f"analysis {a.id} case {case.id}")
    return analysis_out(a, db)


def _image_for(image_id, db, user):
    image = db.get(models.Image, image_id)
    if image is None:
        raise HTTPException(404, "Image not found")
    check_access(db.get(models.Case, image.case_id), user)
    return image


@router.get("/images/{image_id}/file")
def image_file(
    image_id: int,
    db: Session = Depends(get_db),
    user: models.User = Depends(get_current_user)
):
    image = _image_for(image_id, db, user)

    stored_path = Path(image.path)
    image_path = (
        stored_path
        if stored_path.is_absolute()
        else ROOT / stored_path
    )
    if not image_path.is_file():
        raise HTTPException(
            status_code=404,
            detail={
                "database_path": image.path,
                "root_path": str(ROOT),
                "checked_path": str(image_path),
                "exists": image_path.is_file()
            }
        )
    return FileResponse(str(image_path))



@router.get("/images/{image_id}/lesion")
def image_lesion(image_id: int, db: Session = Depends(get_db),
                 user: models.User = Depends(get_current_user)):
    from lesion import detect_lesion, overlay

    image = _image_for(image_id, db, user)
    img = cv2.imread(image.path)
    if img is None:
        raise HTTPException(404, "Image file not found on disk")
    res = detect_lesion(img)
    out = overlay(img, res) if res["found"] else img
    ok, buf = cv2.imencode(".jpg", out)
    return Response(content=buf.tobytes(), media_type="image/jpeg",
                    headers={"X-Lesion-Found": str(res["found"])})


# ---------- clinician ----------

@router.get("/clinician/stats")
def clinician_stats(db: Session = Depends(get_db),
                    user: models.User = Depends(require_roles(*CLINICIAN))):
    today = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    A = models.Analysis
    dist = (db.query(A.predicted_class, func.count(A.id))
            .group_by(A.predicted_class).all())
    return {
        "total_cases": db.query(models.Case).count(),
        "total_analyses": db.query(A).count(),
        "needs_review": db.query(A).filter(A.risk_category.in_(REVIEW),
                                           A.review_status == "pending").count(),
        "reviewed": db.query(A).filter(A.review_status == "reviewed").count(),
        "today": db.query(A).filter(A.created_at >= today).count(),
        "distribution": [{"class": c, "name": NAMES.get(c, c), "count": n}
                         for c, n in dist],
    }


@router.get("/clinician/model-comparison")
def clinician_model_comparison(
    user: models.User = Depends(require_roles(*CLINICIAN))
):
    csv_path = ROOT / "docs" / "model_comparison_val.csv"

    if not csv_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Model comparison CSV not found"
        )

    try:
        content = csv_path.read_text(encoding="utf-8-sig")
    except OSError:
        raise HTTPException(
            status_code=500,
            detail="Could not read model comparison CSV"
        )

    return Response(
        content=content,
        media_type="text/csv"
    )

@router.get("/clinician/queue")
def clinician_queue(status: str = "pending", db: Session = Depends(get_db),
                    user: models.User = Depends(require_roles(*CLINICIAN))):
    A = models.Analysis
    q = db.query(A)
    if status == "pending":
        q = q.filter(A.risk_category.in_(REVIEW), A.review_status == "pending")
    elif status == "reviewed":
        q = q.filter(A.review_status == "reviewed")
    return [analysis_out(a, db) for a in q.order_by(A.id.desc()).limit(100).all()]


class ReviewIn(BaseModel):
    notes: str = ""


@router.post("/clinician/analyses/{analysis_id}/review")
def review(analysis_id: int, data: ReviewIn, db: Session = Depends(get_db),
           user: models.User = Depends(require_roles(*CLINICIAN))):
    a = db.get(models.Analysis, analysis_id)
    if a is None:
        raise HTTPException(404, "Analysis not found")
    a.clinician_notes = data.notes
    a.review_status = "reviewed"
    a.reviewed_by = user.id
    a.reviewed_at = datetime.utcnow()
    db.commit()
    audit(db, user.id, "review_analysis", f"analysis {a.id}")
    return analysis_out(a, db)


# ---------- admin (users and system only, no medical data) ----------

ADMIN = require_roles(models.Role.admin)


@router.get("/admin/stats")
def admin_stats(db: Session = Depends(get_db),
                user: models.User = Depends(ADMIN)):
    A = models.Analysis
    by_role = (db.query(models.User.role, func.count(models.User.id))
               .group_by(models.User.role).all())
    by_model = (db.query(A.model_version, func.count(A.id))
                .group_by(A.model_version).all())
    week = datetime.utcnow() - timedelta(days=7)
    pending = db.query(models.User).filter(
        models.User.requested_role == "clinician",
        models.User.role != models.Role.clinician).count()
    return {
        "users": db.query(models.User).count(),
        "cases": db.query(models.Case).count(),
        "analyses": db.query(A).count(),
        "analyses_7d": db.query(A).filter(A.created_at >= week).count(),
        "pending_clinicians": pending,
        "by_role": [{"role": r.value, "count": n} for r, n in by_role],
        "model_usage": [{"model": m or "unknown", "count": n} for m, n in by_model],
    }


@router.get("/admin/users")
def admin_users(db: Session = Depends(get_db),
                user: models.User = Depends(ADMIN)):
    return [{"id": u.id, "email": u.email, "full_name": u.full_name,
             "role": u.role.value, "requested_role": u.requested_role,
             "is_active": u.is_active, "created_at": u.created_at}
            for u in db.query(models.User).order_by(models.User.id).all()]


class UserPatch(BaseModel):
    role: Optional[models.Role] = None
    is_active: Optional[bool] = None
    clear_request: Optional[bool] = None


@router.patch("/admin/users/{user_id}")
def admin_patch_user(user_id: int, data: UserPatch, db: Session = Depends(get_db),
                     user: models.User = Depends(ADMIN)):
    target = db.get(models.User, user_id)
    if target is None:
        raise HTTPException(404, "User not found")
    if target.id == user.id:
        raise HTTPException(400, "You cannot change your own role or status")
    if data.role is not None:
        target.role = data.role
        target.requested_role = None
    if data.is_active is not None:
        target.is_active = data.is_active
    if data.clear_request:
        target.requested_role = None
    db.commit()
    audit(db, user.id, "admin_update_user", f"user {target.id}")
    return {"id": target.id, "role": target.role.value, "is_active": target.is_active}


@router.get("/admin/activity")
def admin_activity(db: Session = Depends(get_db),
                   user: models.User = Depends(ADMIN)):
    rows = (db.query(models.AuditLog)
            .order_by(models.AuditLog.id.desc()).limit(50).all())
    out = []
    for r in rows:
        u = db.get(models.User, r.user_id) if r.user_id else None
        out.append({"id": r.id, "user": u.email if u else None,
                    "action": r.action, "detail": r.detail,
                    "created_at": r.created_at})
    return out

# ---------- explainability image endpoints ----------

@router.get("/images/{image_id}/processed")
def image_processed(
    image_id: int,
    db: Session = Depends(get_db),
    user: models.User = Depends(get_current_user)
):
    image = _image_for(image_id, db, user)

    img = cv2.imread(image.path)
    if img is None:
        raise HTTPException(404, "Image file not found on disk")

    resized = cv2.resize(img, (224, 224))
    ok, buf = cv2.imencode(".jpg", resized)

    if not ok:
        raise HTTPException(500, "Could not encode processed image")

    return Response(
        content=buf.tobytes(),
        media_type="image/jpeg"
    )


@router.get("/images/{image_id}/mask")
def image_mask(
    image_id: int,
    db: Session = Depends(get_db),
    user: models.User = Depends(get_current_user)
):
    from lesion import detect_lesion

    image = _image_for(image_id, db, user)

    img = cv2.imread(image.path)
    if img is None:
        raise HTTPException(404, "Image file not found on disk")

    res = detect_lesion(img)

    if "mask" not in res:
        raise HTTPException(500, "Lesion detector did not return a mask")

    ok, buf = cv2.imencode(".png", res["mask"])

    if not ok:
        raise HTTPException(500, "Could not encode lesion mask")

    return Response(
        content=buf.tobytes(),
        media_type="image/png"
    )


@router.get("/images/{image_id}/gradcam")
def image_gradcam(
    image_id: int,
    db: Session = Depends(get_db),
    user: models.User = Depends(get_current_user)
):
    from explain import gradcam_overlay

    image = _image_for(image_id, db, user)

    img = cv2.imread(image.path)
    if img is None:
        raise HTTPException(404, "Image file not found on disk")

    result = gradcam_overlay(img)

    if result is None:
        raise HTTPException(
            404,
            "Grad-CAM is not available for this model"
        )

    ok, buf = cv2.imencode(".jpg", result[0])

    if not ok:
        raise HTTPException(500, "Could not encode Grad-CAM image")

    return Response(
        content=buf.tobytes(),
        media_type="image/jpeg"
    )

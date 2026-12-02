"""REST API endpoints for DermAI skin lesion analysis platform."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session

from backend.app.database.connection import get_db
from backend.app.database.repository import AnalysisRepository, UserRepository
from backend.app.schemas.analysis import (
    AnalysisResponse,
    AnalysisSummary,
    EvaluationMetricsResponse,
    ModelStatusResponse,
    ReportCaseRequest,
    VerifyCaseRequest,
)
from backend.app.schemas.auth import (
    AuthResponse,
    DemoAccount,
    LoginRequest,
    RegisterRequest,
    UserResponse
)
from backend.app.services.analysis_service import HAM10000_CLASSES, analysis_service

router = APIRouter()


@router.get("/health", tags=["System"])
async def health_check():
    """Health check endpoint confirming API service status."""
    return {
        "status": "ok",
        "service": "DermAI Backend",
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


@router.get("/model/status", response_model=ModelStatusResponse, tags=["Model"])
async def get_model_status():
    """Return model runtime availability, architecture, device, and class list."""
    return analysis_service.get_model_status()


@router.get("/classes", tags=["Model"])
async def list_diagnostic_classes():
    """List all supported diagnostic classes with their medical descriptions."""
    classes_list = [
        {"code": code, "name": name, "description": name}
        for code, name in HAM10000_CLASSES.items()
    ]
    return {
        "dataset": "HAM10000",
        "total_classes": len(classes_list),
        "classes": classes_list
    }


def _resolve_user_from_token(authorization: Optional[str], db: Session):
    """Resolve authenticated user from Bearer dermai-token-<id> if supplied."""
    if not authorization or not authorization.startswith("Bearer "):
        return None
    token = authorization.replace("Bearer ", "", 1).strip()
    if token.startswith("dermai-token-"):
        user_id = token.replace("dermai-token-", "", 1).strip()
        return UserRepository.get_by_id(db, user_id)
    return None


@router.post("/analyze", response_model=AnalysisResponse, tags=["Analysis"])
async def analyze_skin_lesion(
    image: UploadFile = File(..., description="Dermoscopic or clinical skin lesion image (.jpg, .png, .webp)"),
    patient_id: Optional[str] = Form(None),
    patient_name: Optional[str] = Form(None),
    patient_medical_id: Optional[str] = Form(None),
    assigned_doctor_id: Optional[str] = Form(None),
    assigned_doctor_name: Optional[str] = Form(None),
    report_to_doctor: bool = Form(True),
    authorization: Optional[str] = Header(None),
    db: Session = Depends(get_db)
):
    """Analyze an uploaded skin image: validates format, evaluates quality, predicts lesion class, and reports to doctor."""
    auth_user = _resolve_user_from_token(authorization, db)
    if auth_user and auth_user.role == "patient":
        patient_id = patient_id or auth_user.id
        patient_name = patient_name or auth_user.full_name
        patient_medical_id = patient_medical_id or auth_user.medical_id

    # If patient assigned a doctor ID without name, resolve doctor name from DB
    if assigned_doctor_id and not assigned_doctor_name:
        doc = UserRepository.get_by_id(db, assigned_doctor_id)
        if doc:
            assigned_doctor_name = doc.full_name
    elif report_to_doctor and not assigned_doctor_id and not assigned_doctor_name:
        # Auto-route to primary registered dermatologist if none explicitly chosen
        doctors = UserRepository.list_doctors(db)
        if doctors:
            assigned_doctor_id = doctors[0].id
            assigned_doctor_name = doctors[0].full_name

    return await analysis_service.analyze_image(
        image,
        db,
        patient_info={
            "patient_id": patient_id,
            "patient_name": patient_name,
            "patient_medical_id": patient_medical_id,
        },
        doctor_assignment={
            "reported_to_doctor": report_to_doctor,
            "assigned_doctor_id": assigned_doctor_id,
            "assigned_doctor_name": assigned_doctor_name,
        },
    )


@router.get("/history", tags=["History"])
async def get_analysis_history(
    limit: int = Query(20, ge=1, le=100, description="Page size limit"),
    offset: int = Query(0, ge=0, description="Offset for pagination"),
    class_filter: Optional[str] = Query(None, description="Filter history by diagnostic class code"),
    patient_id: Optional[str] = Query(None, description="Filter by patient user ID"),
    doctor_id: Optional[str] = Query(None, description="Filter by assigned doctor ID"),
    verification_status: Optional[str] = Query(None, description="Filter by 'pending' or 'verified'"),
    reported_only: bool = Query(False, description="Only return scans reported to doctors"),
    db: Session = Depends(get_db)
):
    """Retrieve saved prediction history records from SQLite."""
    records = AnalysisRepository.list_recent(
        db,
        limit=limit,
        offset=offset,
        class_filter=class_filter,
        patient_id=patient_id,
        doctor_id=doctor_id,
        verification_status=verification_status,
        reported_only=reported_only,
    )
    total = AnalysisRepository.count_total(
        db,
        class_filter=class_filter,
        patient_id=patient_id,
        doctor_id=doctor_id,
        verification_status=verification_status,
        reported_only=reported_only,
    )

    items = [r.to_summary_dict() for r in records]

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": items
    }


@router.post("/cases/{analysis_id}/verify", tags=["Clinicians"])
async def verify_patient_case(
    analysis_id: str,
    payload: VerifyCaseRequest,
    authorization: Optional[str] = Header(None),
    db: Session = Depends(get_db)
):
    """Persist a dermatologist's clinical verification verdict and notes on a patient scan."""
    auth_user = _resolve_user_from_token(authorization, db)
    if auth_user and auth_user.role != "doctor":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only doctor accounts can clinically verify patient scans."
        )

    doctor_id = payload.doctor_id or (auth_user.id if auth_user else None)
    doctor_name = payload.doctor_name or (auth_user.full_name if auth_user else None)
    doctor_medical_id = payload.doctor_medical_id or (auth_user.medical_id if auth_user else None)

    if doctor_id and not doctor_name:
        doc = UserRepository.get_by_id(db, doctor_id)
        if doc:
            doctor_name = doc.full_name
            doctor_medical_id = doctor_medical_id or doc.medical_id

    updated = AnalysisRepository.verify_case(
        db=db,
        analysis_id=analysis_id,
        verdict=payload.verdict,
        notes=payload.notes,
        doctor_id=doctor_id,
        doctor_name=doctor_name,
        doctor_medical_id=doctor_medical_id,
    )
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis record with ID '{analysis_id}' was not found."
        )
    return updated.to_dict()


@router.post("/cases/{analysis_id}/report", tags=["Clinicians"])
async def report_case_to_doctor(
    analysis_id: str,
    payload: ReportCaseRequest,
    authorization: Optional[str] = Header(None),
    db: Session = Depends(get_db)
):
    """Report or reassign a patient's skin scan to a dermatologist for review."""
    auth_user = _resolve_user_from_token(authorization, db)
    doctor_name = payload.doctor_name
    if payload.doctor_id and not doctor_name:
        doc = UserRepository.get_by_id(db, payload.doctor_id)
        if doc:
            doctor_name = doc.full_name

    patient_id = payload.patient_id or (auth_user.id if auth_user and auth_user.role == "patient" else None)
    patient_name = payload.patient_name or (auth_user.full_name if auth_user and auth_user.role == "patient" else None)
    patient_medical_id = payload.patient_medical_id or (auth_user.medical_id if auth_user and auth_user.role == "patient" else None)

    updated = AnalysisRepository.report_to_doctor(
        db=db,
        analysis_id=analysis_id,
        doctor_id=payload.doctor_id,
        doctor_name=doctor_name,
        patient_id=patient_id,
        patient_name=patient_name,
        patient_medical_id=patient_medical_id,
    )
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis record with ID '{analysis_id}' was not found."
        )
    return updated.to_dict()


@router.get("/history/{analysis_id}", tags=["History"])
async def get_analysis_by_id(analysis_id: str, db: Session = Depends(get_db)):
    """Retrieve full analysis report and explainability heatmap by ID."""
    record = AnalysisRepository.get_by_id(db, analysis_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis record with ID '{analysis_id}' was not found."
        )
    return record.to_dict()


@router.delete("/history/{analysis_id}", tags=["History"])
async def delete_analysis_record(analysis_id: str, db: Session = Depends(get_db)):
    """Delete a saved analysis record from history."""
    deleted = AnalysisRepository.delete_by_id(db, analysis_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis record with ID '{analysis_id}' was not found."
        )
    return {"message": "Record deleted successfully.", "analysis_id": analysis_id}


@router.get("/reports/evaluation", response_model=EvaluationMetricsResponse, tags=["Reports"])
async def get_evaluation_metrics():
    """Return genuine model evaluation metrics on the held-out test split."""
    metrics_path = Path("reports/metrics/evaluation_metrics.json")
    if not metrics_path.exists():
        return {
            "is_available": False,
            "evaluation_dataset": "HAM10000 Held-out Test Split (15%)",
            "model_architecture": "MobileNetV3",
            "message": "Model evaluation is not available yet. Train and evaluate a model first."
        }

    try:
        with open(metrics_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            "is_available": True,
            "evaluation_dataset": data.get("dataset", "HAM10000 Test Split"),
            "model_architecture": data.get("model_architecture", "MobileNetV3"),
            "overall_accuracy": data.get("overall_accuracy"),
            "balanced_accuracy": data.get("balanced_accuracy"),
            "macro_f1": data.get("macro_f1"),
            "weighted_f1": data.get("weighted_f1"),
            "per_class_metrics": data.get("per_class_metrics"),
            "confusion_matrix": data.get("confusion_matrix"),
            "classes": data.get("classes"),
            "message": "Evaluation metrics loaded successfully."
        }
    except Exception as e:
        return {
            "is_available": False,
            "evaluation_dataset": "HAM10000",
            "model_architecture": "MobileNetV3",
            "message": f"Error reading evaluation report: {str(e)}"
        }


@router.get("/reports/confusion-matrix", tags=["Reports"])
async def get_confusion_matrix_data():
    """Return raw confusion matrix values and label order for frontend plotting."""
    metrics_path = Path("reports/metrics/evaluation_metrics.json")
    if not metrics_path.exists():
        return {
            "is_available": False,
            "message": "Confusion matrix data not available yet."
        }
    try:
        with open(metrics_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            "is_available": True,
            "classes": data.get("classes", list(HAM10000_CLASSES.keys())),
            "matrix": data.get("confusion_matrix", [])
        }
    except Exception as e:
        return {"is_available": False, "message": str(e)}


# ==========================================
# Authentication & Role Endpoints
# ==========================================

@router.post("/auth/register", response_model=AuthResponse, tags=["Authentication"])
async def register_user(payload: RegisterRequest, db: Session = Depends(get_db)):
    """Register a new patient or doctor account."""
    clean_role = payload.role.strip().lower()
    if clean_role not in ["patient", "doctor"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Role must be either 'patient' or 'doctor'."
        )

   
    existing_user = UserRepository.get_by_username_or_email(db, payload.username)
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Username '{payload.username}' is already taken. Please choose another."
        )

    existing_email = UserRepository.get_by_username_or_email(db, payload.email)
    if existing_email:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Email '{payload.email}' is already registered. Please sign in."
        )

    # Generate medical_id if omitted
    medical_id = payload.medical_id
    if not medical_id:
        prefix = "MD" if clean_role == "doctor" else "PAT"
        import random
        medical_id = f"{prefix}-{random.randint(10000, 99999)}"

    user = UserRepository.create_user(
        db=db,
        username=payload.username,
        email=payload.email,
        password=payload.password,
        role=clean_role,
        full_name=payload.full_name,
        medical_id=medical_id,
        specialization=payload.specialization or ("Dermatology Specialist" if clean_role == "doctor" else "Patient"),
        hospital=payload.hospital or ("DermAI Tele-Dermatology Clinic" if clean_role == "doctor" else "General Outpatient"),
    )

    token = f"dermai-token-{user.id}"
    return {
        "token": token,
        "user": user.to_dict(),
        "message": f"Welcome to DermAI, {user.full_name}! Account created as {user.role.title()}."
    }


@router.post("/auth/login", response_model=AuthResponse, tags=["Authentication"])
async def login_user(payload: LoginRequest, db: Session = Depends(get_db)):
    """Authenticate patient or doctor and return profile + session token."""
    user = UserRepository.get_by_username_or_email(db, payload.identifier)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Account not found. Please verify your username or email address."
        )

    if not UserRepository.verify_password(payload.password, user.password_hash, user.salt):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect password. Please try again."
        )

    # Optional role check to ensure logging in through the correct portal
    if payload.role and payload.role.lower() != user.role.lower():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"This account is registered as a {user.role.title()}. Please sign in via the {user.role.title()} portal."
        )

    token = f"dermai-token-{user.id}"
    greeting = f"Welcome Dr. {user.full_name}" if user.role == "doctor" else f"Welcome back, {user.full_name}!"
    return {
        "token": token,
        "user": user.to_dict(),
        "message": greeting
    }


@router.get("/auth/demo-users", tags=["Authentication"])
async def get_demo_accounts():
    """Return pre-configured user credentials for instant testing."""
    return {
        "accounts": [
            {
                "role": "patient",
                "email": "patient@dermai.org",
                "password": "patient123",
                "full_name": "Alex Johnson",
                "medical_id": "PAT-40291",
                "specialization": "Patient",
                "description": "Patient portal: Upload skin images, risk evaluation, scan history, doctor consultation request."
            },
            {
                "role": "doctor",
                "email": "doctor@dermai.org",
                "password": "doctor123",
                "full_name": "Dr. Sarah Smith, MD",
                "medical_id": "LIC-DM-84920",
                "specialization": "Consultant Dermatologist & Dermato-Oncologist",
                "description": "Doctor portal: Differential diagnosis across all 7 HAM10000 classes, Grad-CAM activation inspection, patient case notes."
            }
        ]
    }


@router.get("/doctors", tags=["Clinicians"])
async def list_available_doctors(db: Session = Depends(get_db)):
    """List certified dermatologists available for patient referral."""
    doctors = UserRepository.list_doctors(db)
    return {
        "total": len(doctors),
        "doctors": [
            {
                "id": doc.id,
                "name": doc.full_name,
                "medical_id": doc.medical_id,
                "specialization": doc.specialization or "Dermatologist",
                "hospital": doc.hospital or "DermAI Tele-Dermatology Clinic",
                "available": True
            }
            for doc in doctors
        ]
    }


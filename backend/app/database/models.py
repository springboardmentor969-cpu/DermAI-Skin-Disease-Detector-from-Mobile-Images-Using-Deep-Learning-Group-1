"""SQLAlchemy ORM models for DermAI prediction history."""

import json
from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text
from backend.app.database.connection import Base


class AnalysisRecord(Base):
    """Stores individual skin lesion analysis results and quality audit logs."""
    __tablename__ = "analyses"

    analysis_id = Column(String(36), primary_key=True, index=True)
    timestamp = Column(String(30), default=lambda: datetime.now(timezone.utc).isoformat(), index=True)
    
    # Classification results
    predicted_class = Column(String(16), nullable=False, index=True)
    predicted_class_name = Column(String(128), nullable=False)
    confidence_score = Column(Float, nullable=False)
    top_predictions_json = Column(Text, nullable=False)  # JSON-encoded List[TopPrediction]
    class_probabilities_json = Column(Text, nullable=True)  # JSON-encoded Dict[str, float]
    
    # Quality assessment
    quality_status = Column(String(16), nullable=False)  # "Good", "Review", "Poor"
    blur_score = Column(Float, nullable=False)
    brightness_score = Column(Float, nullable=False)
    resolution = Column(String(32), nullable=False)  # e.g. "600x450"
    quality_messages_json = Column(Text, nullable=True)
    
    # Execution & system metadata
    inference_time_ms = Column(Float, nullable=False)
    model_version = Column(String(64), nullable=False)
    
    # Explainability & stored images
    has_gradcam = Column(Boolean, default=False)
    gradcam_overlay_base64 = Column(Text, nullable=True)
    gradcam_heatmap_base64 = Column(Text, nullable=True)
    preprocessed_base64 = Column(Text, nullable=True)
    lesion_mask_base64 = Column(Text, nullable=True)
    lesion_overlay_base64 = Column(Text, nullable=True)
    original_image_base64 = Column(Text, nullable=True)

    # Quality detail & clinical review
    sharpness_score = Column(Float, nullable=True)
    contrast_score = Column(Float, nullable=True)
    color_diversity_score = Column(Float, nullable=True)
    clinical_review_json = Column(Text, nullable=True)

    # Patient attribution & doctor verification workflow
    patient_id = Column(String(36), nullable=True, index=True)
    patient_name = Column(String(128), nullable=True)
    patient_medical_id = Column(String(64), nullable=True)
    reported_to_doctor = Column(Boolean, default=True)
    assigned_doctor_id = Column(String(36), nullable=True, index=True)
    assigned_doctor_name = Column(String(128), nullable=True)
    verification_status = Column(String(32), default="pending", index=True)
    doctor_verdict = Column(String(256), nullable=True)
    doctor_notes = Column(Text, nullable=True)
    verified_by_doctor_id = Column(String(36), nullable=True)
    verified_by_doctor_name = Column(String(128), nullable=True)
    verified_by_medical_id = Column(String(64), nullable=True)
    verified_at = Column(String(32), nullable=True)

    def to_dict(self) -> dict:
        """Convert database entity to dictionary."""
        clinical_review = json.loads(self.clinical_review_json) if self.clinical_review_json else None
        patient_info = (
            {
                "patient_id": self.patient_id,
                "patient_name": self.patient_name,
                "patient_medical_id": self.patient_medical_id,
            }
            if (self.patient_id or self.patient_name or self.patient_medical_id)
            else None
        )
        doctor_verification = {
            "reported_to_doctor": bool(self.reported_to_doctor if self.reported_to_doctor is not None else True),
            "assigned_doctor_id": self.assigned_doctor_id,
            "assigned_doctor_name": self.assigned_doctor_name,
            "verification_status": self.verification_status or "pending",
            "doctor_verdict": self.doctor_verdict,
            "doctor_notes": self.doctor_notes,
            "verified_by_doctor_id": self.verified_by_doctor_id,
            "verified_by_doctor_name": self.verified_by_doctor_name,
            "verified_by_medical_id": self.verified_by_medical_id,
            "verified_at": self.verified_at,
        }
        return {
            "analysis_id": self.analysis_id,
            "timestamp": self.timestamp,
            "predicted_class": self.predicted_class,
            "predicted_class_name": self.predicted_class_name,
            "confidence_score": round(self.confidence_score, 4),
            "top_predictions": json.loads(self.top_predictions_json) if self.top_predictions_json else [],
            "class_probabilities": json.loads(self.class_probabilities_json) if self.class_probabilities_json else {},
            "image_quality": {
                "quality_status": self.quality_status,
                "blur_score": round(self.blur_score, 2),
                "brightness_score": round(self.brightness_score, 2),
                "resolution": [int(x) for x in self.resolution.split("x")] if "x" in self.resolution else [0, 0],
                "quality_messages": json.loads(self.quality_messages_json) if self.quality_messages_json else [],
                "accepted_for_analysis": self.quality_status != "Poor",
                "sharpness_score": round(self.sharpness_score, 4) if self.sharpness_score is not None else None,
                "contrast_score": round(self.contrast_score, 4) if self.contrast_score is not None else None,
                "color_diversity_score": round(self.color_diversity_score, 4) if self.color_diversity_score is not None else None,
            },
            "inference_time_ms": round(self.inference_time_ms, 2),
            "model_version": self.model_version,
            "has_gradcam": self.has_gradcam,
            "original_image_base64": self.original_image_base64,
            "explainability": {
                "overlay_base64": self.gradcam_overlay_base64,
                "heatmap_base64": self.gradcam_heatmap_base64,
                "preprocessed_base64": self.preprocessed_base64,
                "lesion_mask_base64": self.lesion_mask_base64,
                "lesion_overlay_base64": self.lesion_overlay_base64,
                "target_layer": "CNN Features",
                "explanation_note": "Grad-CAM highlights regions influencing the model classification."
            } if self.has_gradcam and self.gradcam_overlay_base64 else None,
            "clinical_review": clinical_review,
            "patient_info": patient_info,
            "doctor_verification": doctor_verification,
        }

    def to_summary_dict(self) -> dict:
        """Convert database entity to lightweight summary dictionary for history and portal queues."""
        clinical_review = json.loads(self.clinical_review_json) if self.clinical_review_json else None
        return {
            "analysis_id": self.analysis_id,
            "timestamp": self.timestamp,
            "predicted_class": self.predicted_class,
            "predicted_class_name": self.predicted_class_name,
            "confidence_score": round(self.confidence_score, 4),
            "quality_status": self.quality_status,
            "inference_time_ms": round(self.inference_time_ms, 2),
            "model_version": self.model_version,
            "patient_id": self.patient_id,
            "patient_name": self.patient_name,
            "patient_medical_id": self.patient_medical_id,
            "reported_to_doctor": bool(self.reported_to_doctor if self.reported_to_doctor is not None else True),
            "assigned_doctor_id": self.assigned_doctor_id,
            "assigned_doctor_name": self.assigned_doctor_name,
            "verification_status": self.verification_status or "pending",
            "doctor_verdict": self.doctor_verdict,
            "doctor_notes": self.doctor_notes,
            "verified_by_doctor_id": self.verified_by_doctor_id,
            "verified_by_doctor_name": self.verified_by_doctor_name,
            "verified_by_medical_id": self.verified_by_medical_id,
            "verified_at": self.verified_at,
            "clinical_review_status": clinical_review.get("status_label") if isinstance(clinical_review, dict) else None,
            "clinical_review_flagged": clinical_review.get("flagged") if isinstance(clinical_review, dict) else None,
        }


class User(Base):
    """User account model for patients and doctors."""
    __tablename__ = "users"

    id = Column(String(36), primary_key=True, index=True)
    username = Column(String(64), unique=True, index=True, nullable=False)
    email = Column(String(128), unique=True, index=True, nullable=False)
    password_hash = Column(String(128), nullable=False)
    salt = Column(String(64), nullable=False)
    role = Column(String(20), nullable=False, default="patient")  # "patient" | "doctor"
    full_name = Column(String(128), nullable=False)
    medical_id = Column(String(64), nullable=True)  # e.g. "MD-49201" for doctors or "P-1002" for patients
    specialization = Column(String(128), nullable=True)  # e.g. "Dermatologist", "General Practitioner"
    hospital = Column(String(128), nullable=True)  # e.g. "DermAI Dermatology Clinic"
    created_at = Column(String(30), default=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict:
        """Convert user database entity to dictionary."""
        return {
            "id": self.id,
            "username": self.username,
            "email": self.email,
            "role": self.role,
            "full_name": self.full_name,
            "medical_id": self.medical_id,
            "specialization": self.specialization,
            "hospital": self.hospital,
            "created_at": self.created_at,
        }

"""Repository for persisting and querying analysis history records and user accounts."""

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.database.connection import Base, engine, SessionLocal
from backend.app.database.models import AnalysisRecord, User


def _ensure_analysis_columns():
    """Add new columns to an existing SQLite analyses table without losing stored rows."""
    expected_columns = {
        "gradcam_heatmap_base64": "TEXT",
        "preprocessed_base64": "TEXT",
        "lesion_mask_base64": "TEXT",
        "lesion_overlay_base64": "TEXT",
        "original_image_base64": "TEXT",
        "sharpness_score": "FLOAT",
        "contrast_score": "FLOAT",
        "color_diversity_score": "FLOAT",
        "clinical_review_json": "TEXT",
        "patient_id": "VARCHAR(36)",
        "patient_name": "VARCHAR(128)",
        "patient_medical_id": "VARCHAR(64)",
        "reported_to_doctor": "BOOLEAN DEFAULT 1",
        "assigned_doctor_id": "VARCHAR(36)",
        "assigned_doctor_name": "VARCHAR(128)",
        "verification_status": "VARCHAR(32) DEFAULT 'pending'",
        "doctor_verdict": "VARCHAR(256)",
        "doctor_notes": "TEXT",
        "verified_by_doctor_id": "VARCHAR(36)",
        "verified_by_doctor_name": "VARCHAR(128)",
        "verified_by_medical_id": "VARCHAR(64)",
        "verified_at": "VARCHAR(32)",
    }
    with engine.begin() as conn:
        existing = {row[1] for row in conn.execute(text("PRAGMA table_info(analyses)")).fetchall()}
        for col_name, col_type in expected_columns.items():
            if col_name not in existing:
                conn.execute(text(f"ALTER TABLE analyses ADD COLUMN {col_name} {col_type}"))


def init_db():
    """Create database tables if they do not exist, apply additive migrations, and seed default accounts."""
    Base.metadata.create_all(bind=engine)
    try:
        _ensure_analysis_columns()
    except Exception as e:
        print(f"[!] Schema migration note: {e}")
    db = SessionLocal()
    try:
        UserRepository.seed_default_users(db)
    except Exception as e:
        print(f"[!] User seeding note: {e}")
    finally:
        db.close()


class AnalysisRepository:
    """Data access layer for analysis records."""

    @staticmethod
    def create_record(db: Session, analysis_data: Dict) -> AnalysisRecord:
        """Create and commit a new analysis record."""
        explainability = analysis_data.get("explainability") or {}
        patient_info = analysis_data.get("patient_info") or {}
        doctor_verification = analysis_data.get("doctor_verification") or {}
        image_quality = analysis_data["image_quality"]
        clinical_review = analysis_data.get("clinical_review")

        record = AnalysisRecord(
            analysis_id=analysis_data["analysis_id"],
            timestamp=analysis_data["timestamp"],
            predicted_class=analysis_data["predicted_class"],
            predicted_class_name=analysis_data["predicted_class_name"],
            confidence_score=analysis_data["confidence_score"],
            top_predictions_json=json.dumps(analysis_data.get("top_predictions", [])),
            class_probabilities_json=json.dumps(analysis_data.get("class_probabilities", {})),
            quality_status=image_quality["quality_status"],
            blur_score=image_quality["blur_score"],
            brightness_score=image_quality["brightness_score"],
            resolution=f"{image_quality['resolution'][0]}x{image_quality['resolution'][1]}",
            quality_messages_json=json.dumps(image_quality.get("quality_messages", [])),
            sharpness_score=image_quality.get("sharpness_score"),
            contrast_score=image_quality.get("contrast_score"),
            color_diversity_score=image_quality.get("color_diversity_score"),
            inference_time_ms=analysis_data["inference_time_ms"],
            model_version=analysis_data["model_version"],
            has_gradcam=bool(explainability),
            gradcam_overlay_base64=explainability.get("overlay_base64"),
            gradcam_heatmap_base64=explainability.get("heatmap_base64"),
            preprocessed_base64=explainability.get("preprocessed_base64"),
            lesion_mask_base64=explainability.get("lesion_mask_base64"),
            lesion_overlay_base64=explainability.get("lesion_overlay_base64"),
            original_image_base64=analysis_data.get("original_image_base64"),
            clinical_review_json=json.dumps(clinical_review) if clinical_review else None,
            patient_id=patient_info.get("patient_id"),
            patient_name=patient_info.get("patient_name"),
            patient_medical_id=patient_info.get("patient_medical_id"),
            reported_to_doctor=doctor_verification.get("reported_to_doctor", True),
            assigned_doctor_id=doctor_verification.get("assigned_doctor_id"),
            assigned_doctor_name=doctor_verification.get("assigned_doctor_name"),
            verification_status=doctor_verification.get("verification_status", "pending"),
            doctor_verdict=doctor_verification.get("doctor_verdict"),
            doctor_notes=doctor_verification.get("doctor_notes"),
            verified_by_doctor_id=doctor_verification.get("verified_by_doctor_id"),
            verified_by_doctor_name=doctor_verification.get("verified_by_doctor_name"),
            verified_by_medical_id=doctor_verification.get("verified_by_medical_id"),
            verified_at=doctor_verification.get("verified_at"),
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record

    @staticmethod
    def get_by_id(db: Session, analysis_id: str) -> Optional[AnalysisRecord]:
        """Retrieve a specific record by analysis_id."""
        return db.query(AnalysisRecord).filter(AnalysisRecord.analysis_id == analysis_id).first()

    @staticmethod
    def _apply_filters(
        query,
        class_filter: Optional[str] = None,
        patient_id: Optional[str] = None,
        doctor_id: Optional[str] = None,
        verification_status: Optional[str] = None,
        reported_only: bool = False,
    ):
        """Apply optional query filters consistently across list and count queries."""
        if class_filter:
            query = query.filter(AnalysisRecord.predicted_class == class_filter)
        if patient_id:
            query = query.filter(AnalysisRecord.patient_id == patient_id)
        if doctor_id:
            query = query.filter(
                (AnalysisRecord.assigned_doctor_id == doctor_id)
                | (AnalysisRecord.assigned_doctor_id.is_(None))
            )
        if verification_status:
            query = query.filter(AnalysisRecord.verification_status == verification_status)
        if reported_only:
            query = query.filter(
                (AnalysisRecord.reported_to_doctor.is_(True))
                | (AnalysisRecord.reported_to_doctor.is_(None))
            )
        return query

    @staticmethod
    def list_recent(
        db: Session,
        limit: int = 50,
        offset: int = 0,
        class_filter: Optional[str] = None,
        patient_id: Optional[str] = None,
        doctor_id: Optional[str] = None,
        verification_status: Optional[str] = None,
        reported_only: bool = False,
    ) -> List[AnalysisRecord]:
        """Retrieve paginated analysis history with optional filtering."""
        query = AnalysisRepository._apply_filters(
            db.query(AnalysisRecord),
            class_filter=class_filter,
            patient_id=patient_id,
            doctor_id=doctor_id,
            verification_status=verification_status,
            reported_only=reported_only,
        )
        return query.order_by(AnalysisRecord.timestamp.desc()).offset(offset).limit(limit).all()

    @staticmethod
    def count_total(
        db: Session,
        class_filter: Optional[str] = None,
        patient_id: Optional[str] = None,
        doctor_id: Optional[str] = None,
        verification_status: Optional[str] = None,
        reported_only: bool = False,
    ) -> int:
        """Count total stored records matching filters."""
        query = AnalysisRepository._apply_filters(
            db.query(AnalysisRecord),
            class_filter=class_filter,
            patient_id=patient_id,
            doctor_id=doctor_id,
            verification_status=verification_status,
            reported_only=reported_only,
        )
        return query.count()

    @staticmethod
    def verify_case(
        db: Session,
        analysis_id: str,
        verdict: str,
        notes: Optional[str] = None,
        doctor_id: Optional[str] = None,
        doctor_name: Optional[str] = None,
        doctor_medical_id: Optional[str] = None,
    ) -> Optional[AnalysisRecord]:
        """Persist a doctor's clinical verification verdict and notes on an analysis record."""
        record = db.query(AnalysisRecord).filter(AnalysisRecord.analysis_id == analysis_id).first()
        if not record:
            return None

        record.reported_to_doctor = True
        record.verification_status = "verified"
        record.doctor_verdict = verdict.strip()
        record.doctor_notes = (notes or "").strip()
        record.verified_by_doctor_id = doctor_id
        record.verified_by_doctor_name = doctor_name or "Attending Dermatologist"
        record.verified_by_medical_id = doctor_medical_id
        record.verified_at = datetime.now(timezone.utc).isoformat()
        if not record.assigned_doctor_id and doctor_id:
            record.assigned_doctor_id = doctor_id
            record.assigned_doctor_name = record.verified_by_doctor_name

        db.commit()
        db.refresh(record)
        return record

    @staticmethod
    def report_to_doctor(
        db: Session,
        analysis_id: str,
        doctor_id: Optional[str] = None,
        doctor_name: Optional[str] = None,
        patient_id: Optional[str] = None,
        patient_name: Optional[str] = None,
        patient_medical_id: Optional[str] = None,
    ) -> Optional[AnalysisRecord]:
        """Assign or escalate an existing scan record to a dermatologist for review."""
        record = db.query(AnalysisRecord).filter(AnalysisRecord.analysis_id == analysis_id).first()
        if not record:
            return None

        record.reported_to_doctor = True
        if doctor_id is not None:
            record.assigned_doctor_id = doctor_id
        if doctor_name is not None:
            record.assigned_doctor_name = doctor_name
        if not record.verification_status:
            record.verification_status = "pending"
        if patient_id and not record.patient_id:
            record.patient_id = patient_id
        if patient_name and not record.patient_name:
            record.patient_name = patient_name
        if patient_medical_id and not record.patient_medical_id:
            record.patient_medical_id = patient_medical_id

        db.commit()
        db.refresh(record)
        return record

    @staticmethod
    def delete_by_id(db: Session, analysis_id: str) -> bool:
        """Delete a record by analysis_id."""
        record = db.query(AnalysisRecord).filter(AnalysisRecord.analysis_id == analysis_id).first()
        if record:
            db.delete(record)
            db.commit()
            return True
        return False


class UserRepository:
    """Data access and authentication helper for user accounts."""

    @staticmethod
    def hash_password(password: str, salt: Optional[str] = None) -> tuple[str, str]:
        """Hash a plaintext password with SHA-256 and unique salt."""
        if not salt:
            salt = os.urandom(16).hex()
        pwd_hash = hashlib.sha256((password + salt).encode("utf-8")).hexdigest()
        return pwd_hash, salt

    @staticmethod
    def verify_password(password: str, hashed: str, salt: str) -> bool:
        """Verify candidate password against stored salt and hash."""
        expected_hash, _ = UserRepository.hash_password(password, salt)
        return expected_hash == hashed

    @staticmethod
    def create_user(
        db: Session,
        username: str,
        email: str,
        password: str,
        role: str = "patient",
        full_name: str = "",
        medical_id: Optional[str] = None,
        specialization: Optional[str] = None,
        hospital: Optional[str] = None,
    ) -> User:
        """Create and store a new user in the database."""
        pwd_hash, salt = UserRepository.hash_password(password)
        user = User(
            id=str(uuid.uuid4()),
            username=username.strip().lower(),
            email=email.strip().lower(),
            password_hash=pwd_hash,
            salt=salt,
            role=role.strip().lower(),
            full_name=full_name.strip() or username,
            medical_id=medical_id.strip() if medical_id else None,
            specialization=specialization.strip() if specialization else None,
            hospital=hospital.strip() if hospital else None,
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        return user

    @staticmethod
    def get_by_id(db: Session, user_id: str) -> Optional[User]:
        """Retrieve user by UUID."""
        return db.query(User).filter(User.id == user_id).first()

    @staticmethod
    def get_by_username_or_email(db: Session, identifier: str) -> Optional[User]:
        """Retrieve user by either username or email."""
        clean_id = identifier.strip().lower()
        return db.query(User).filter(
            (User.username == clean_id) | (User.email == clean_id)
        ).first()

    @staticmethod
    def list_doctors(db: Session) -> List[User]:
        """Return list of registered doctor accounts."""
        return db.query(User).filter(User.role == "doctor").all()

    @staticmethod
    def seed_default_users(db: Session):
        """Seed demo doctor and patient accounts if absent."""
        # 1. Doctor account
        doc = UserRepository.get_by_username_or_email(db, "doctor@dermai.org")
        if not doc:
            UserRepository.create_user(
                db=db,
                username="dr.smith",
                email="doctor@dermai.org",
                password="doctor123",
                role="doctor",
                full_name="Dr. Sarah Smith, MD",
                medical_id="LIC-DM-84920",
                specialization="Consultant Dermatologist & Dermato-Oncologist",
                hospital="St. Jude Dermato-Clinical Center",
            )
            print("[+] Seeded demo doctor account: doctor@dermai.org")

        # 2. Patient account
        pat = UserRepository.get_by_username_or_email(db, "patient@dermai.org")
        if not pat:
            UserRepository.create_user(
                db=db,
                username="alex.johnson",
                email="patient@dermai.org",
                password="patient123",
                role="patient",
                full_name="Alex Johnson",
                medical_id="PAT-40291",
                specialization="Registered Patient",
                hospital="Outpatient Dermatology Clinic",
            )
            print("[+] Seeded demo patient account: patient@dermai.org")

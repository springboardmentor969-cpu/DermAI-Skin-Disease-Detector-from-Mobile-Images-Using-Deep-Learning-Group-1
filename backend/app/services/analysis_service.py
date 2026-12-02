"""Service layer orchestrating image validation, quality evaluation, inference, and history storage."""

import base64
import io
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
from fastapi import HTTPException, UploadFile, status
from PIL import Image
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.database.repository import AnalysisRepository
from backend.app.schemas.analysis import AnalysisResponse, ImageQualitySchema, TopPrediction
from backend.app.utils.image_validation import validate_image_upload
from ml.quality.image_quality import assess_image_quality

HAM10000_CLASSES = {
    "akiec": "Actinic keratoses and intraepithelial carcinoma / Bowen's disease",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions (solar lentigines / seborrheic keratoses)",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi (Common moles)",
    "vasc": "Vascular lesions (angiomas, pyogenic granulomas)"
}


class AnalysisService:
    """Coordinates skin lesion analysis pipeline."""

    def __init__(self):
        self.predictor = None
        self._init_predictor()

    def _init_predictor(self):
        """Attempt to initialize the ML predictor if checkpoint is present."""
        try:
            from ml.inference.predictor import SkinLesionPredictor
            checkpoint_file = Path(settings.MODEL_CHECKPOINT_PATH)
            if checkpoint_file.exists():
                self.predictor = SkinLesionPredictor(checkpoint_path=checkpoint_file, device=settings.DEVICE)
                print(f"[+] Loaded model checkpoint from: {checkpoint_file}")
            else:
                self.predictor = None
        except Exception as e:
            print(f"[!] Predictor initialization note: {e}")
            self.predictor = None

    def get_model_status(self) -> Dict:
        """Report model operational status and loaded weights information."""
        ckpt_path = Path(settings.MODEL_CHECKPOINT_PATH)
        is_loaded = self.predictor is not None and self.predictor.is_ready()

        return {
            "is_loaded": is_loaded,
            "model_name": settings.MODEL_ARCHITECTURE,
            "model_version": "MobileNetV3-HAM10000-v1" if is_loaded else "Unloaded",
            "checkpoint_path": str(ckpt_path),
            "device": settings.DEVICE,
            "num_classes": 7,
            "supported_classes": list(HAM10000_CLASSES.keys()),
            "message": (
                "Model is loaded and ready for deep learning inference."
                if is_loaded
                else f"Checkpoint not found at '{ckpt_path}'. Run training (Phase 4) or ensure weights exist."
            )
        }

    @staticmethod
    def _encode_original_thumbnail(pil_image: Image.Image, max_size: int = 512) -> str:
        """Encode the uploaded image as a compact JPEG data URL for persistent report viewing."""
        img = pil_image.convert("RGB")
        img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=86)
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

    async def analyze_image(
        self,
        file: UploadFile,
        db: Session,
        patient_info: Optional[Dict] = None,
        doctor_assignment: Optional[Dict] = None,
    ) -> Dict:
        """Execute complete analysis pipeline for an uploaded image."""
        start_time = time.perf_counter()
        analysis_id = str(uuid.uuid4())
        timestamp_iso = datetime.now(timezone.utc).isoformat()

        # 1. Validate file format, size, and dimensions
        raw_bytes, pil_image = await validate_image_upload(file)
        original_image_b64 = self._encode_original_thumbnail(pil_image)

        # 2. Heuristic Image Quality Assessment
        quality_res = assess_image_quality(pil_image)
        quality_dict = quality_res.to_dict()

        # If image is unusable (Poor), reject with clear clinical research advisory
        if not quality_res.accepted_for_analysis:
            inference_ms = (time.perf_counter() - start_time) * 1000
            error_details = "; ".join(quality_res.quality_messages)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Image rejected due to poor quality: {error_details}. Please upload a clearer, properly focused image."
            )

        # 3. Model Inference, TTA & Grad-CAM
        if self.predictor and self.predictor.is_ready():
            pred_res = self.predictor.predict(
                pil_image,
                generate_gradcam=settings.ENABLE_GRADCAM,
                temperature=settings.SOFTMAX_TEMPERATURE,
                use_tta=settings.ENABLE_TTA,
                quality_status=quality_res.quality_status,
            )
            predicted_class = pred_res["predicted_class"]
            predicted_name = HAM10000_CLASSES.get(predicted_class, predicted_class)
            confidence_score = pred_res["confidence_score"]
            top_predictions = pred_res["top_predictions"]
            class_probs = pred_res["class_probabilities"]
            gradcam_data = pred_res.get("explainability")
            clinical_review = pred_res.get("clinical_review")
            model_ver = pred_res.get("model_version", settings.MODEL_ARCHITECTURE)
        else:
            # Model checkpoint pending notice
            predicted_class = "pending"
            predicted_name = "Model Checkpoint Pending (Train or Provide Weights in Phase 4)"
            confidence_score = 0.0
            top_predictions = []
            class_probs = {}
            gradcam_data = None
            clinical_review = None
            model_ver = "None"

        inference_time_ms = (time.perf_counter() - start_time) * 1000

        clean_patient = None
        if patient_info and any(patient_info.get(k) for k in ("patient_id", "patient_name", "patient_medical_id")):
            clean_patient = {
                "patient_id": patient_info.get("patient_id"),
                "patient_name": patient_info.get("patient_name"),
                "patient_medical_id": patient_info.get("patient_medical_id"),
            }

        assign_info = doctor_assignment or {}
        doctor_verification = {
            "reported_to_doctor": bool(assign_info.get("reported_to_doctor", True)),
            "assigned_doctor_id": assign_info.get("assigned_doctor_id"),
            "assigned_doctor_name": assign_info.get("assigned_doctor_name"),
            "verification_status": "pending",
            "doctor_verdict": None,
            "doctor_notes": None,
            "verified_by_doctor_id": None,
            "verified_by_doctor_name": None,
            "verified_by_medical_id": None,
            "verified_at": None,
        }

        payload = {
            "analysis_id": analysis_id,
            "timestamp": timestamp_iso,
            "predicted_class": predicted_class,
            "predicted_class_name": predicted_name,
            "confidence_score": confidence_score,
            "top_predictions": top_predictions,
            "class_probabilities": class_probs,
            "image_quality": quality_dict,
            "inference_time_ms": round(inference_time_ms, 2),
            "model_version": model_ver,
            "original_image_base64": original_image_b64,
            "explainability": gradcam_data,
            "clinical_review": clinical_review,
            "patient_info": clean_patient,
            "doctor_verification": doctor_verification,
            "disclaimer": (
                "DermAI is an educational research prototype for skin-lesion image classification. "
                "Its predictions are based on dataset classes and statistical correlations; they may be inaccurate. "
                "DermAI is not a diagnostic tool and must not replace assessment by a qualified physician or dermatologist."
            )
        }

        # 4. Save to local SQLite database if prediction was performed
        if predicted_class != "pending":
            try:
                AnalysisRepository.create_record(db, payload)
            except Exception as e:
                print(f"[!] Warning: Failed to persist analysis to database: {e}")

        return payload


analysis_service = AnalysisService()

"""Pydantic schemas for request and response serialization."""

from datetime import datetime
from typing import Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class TopPrediction(BaseModel):
    """Single prediction entry with probability and class details."""
    class_code: str = Field(..., description="Dataset diagnostic code (e.g., 'mel', 'nv')")
    class_name: str = Field(..., description="Full clinical diagnostic name")
    probability: float = Field(..., description="Softmax output probability (0.0 to 1.0)")
    percentage: float = Field(..., description="Formatted probability percentage (0 to 100%)")


class ImageQualitySchema(BaseModel):
    """Image quality assessment response."""
    quality_status: str = Field(..., description="'Good', 'Review', or 'Poor'")
    blur_score: float = Field(..., description="Sharpness score via Laplacian variance")
    brightness_score: float = Field(..., description="Mean pixel luminance (0 to 255)")
    resolution: List[int] = Field(..., description="[width, height] in pixels")
    quality_messages: List[str] = Field(default_factory=list, description="Quality findings or advisories")
    accepted_for_analysis: bool = Field(..., description="Whether image meets minimum quality criteria")
    sharpness_score: Optional[float] = Field(None, description="Normalized sharpness score (0.0 to 1.0)")
    contrast_score: Optional[float] = Field(None, description="Normalized contrast score (0.0 to 1.0)")
    color_diversity_score: Optional[float] = Field(None, description="Normalized color diversity score (0.0 to 1.0)")


class GradCAMVisualization(BaseModel):
    """Grad-CAM and lesion segmentation visual explainability data."""
    overlay_base64: str = Field(..., description="Base64 encoded JPEG heatmap overlay")
    heatmap_base64: Optional[str] = Field(None, description="Base64 encoded pure jet colormap heatmap")
    preprocessed_base64: Optional[str] = Field(None, description="Base64 encoded preprocessed 224x224 image")
    lesion_mask_base64: Optional[str] = Field(None, description="Base64 encoded binary lesion segmentation mask")
    lesion_overlay_base64: Optional[str] = Field(None, description="Base64 encoded image with green lesion contour and ROI box")
    target_layer: str = Field(..., description="Convolutional layer examined (e.g., 'features.16')")
    explanation_note: str = Field(
        default="Grad-CAM highlights regions that influenced the model's classification. It does not provide medical proof.",
        description="Clinical explainability advisory"
    )


class ClinicalReviewSchema(BaseModel):
    """Automated clinical screening rule evaluation summary."""
    flagged: bool = Field(..., description="True when any screening rule trigger fired")
    status_label: str = Field(..., description="'flagged' or 'not flagged'")
    summary: str = Field(..., description="Human-readable screening explanation")
    triggers: List[str] = Field(default_factory=list, description="List of screening triggers that fired")
    morphology: Optional[Dict] = Field(None, description="Geometric lesion mask metrics")


class PatientInfoSchema(BaseModel):
    """Patient attribution attached to a lesion scan."""
    patient_id: Optional[str] = None
    patient_name: Optional[str] = None
    patient_medical_id: Optional[str] = None


class DoctorVerificationSchema(BaseModel):
    """Doctor referral and verification status on a lesion scan."""
    reported_to_doctor: bool = True
    assigned_doctor_id: Optional[str] = None
    assigned_doctor_name: Optional[str] = None
    verification_status: str = "pending"
    doctor_verdict: Optional[str] = None
    doctor_notes: Optional[str] = None
    verified_by_doctor_id: Optional[str] = None
    verified_by_doctor_name: Optional[str] = None
    verified_by_medical_id: Optional[str] = None
    verified_at: Optional[str] = None


class VerifyCaseRequest(BaseModel):
    """Doctor clinical verification payload."""
    verdict: str = Field(..., min_length=2, description="Clinical triage verdict")
    notes: Optional[str] = Field("", description="Physician observation notes")
    doctor_id: Optional[str] = None
    doctor_name: Optional[str] = None
    doctor_medical_id: Optional[str] = None


class ReportCaseRequest(BaseModel):
    """Patient request to report/assign an analysis scan to a doctor."""
    doctor_id: Optional[str] = None
    doctor_name: Optional[str] = None
    patient_id: Optional[str] = None
    patient_name: Optional[str] = None
    patient_medical_id: Optional[str] = None


class AnalysisResponse(BaseModel):
    """Complete analysis response returned by /api/analyze."""
    analysis_id: str = Field(..., description="Unique UUID identifier for this analysis")
    timestamp: str = Field(..., description="ISO 8601 analysis timestamp")
    predicted_class: str = Field(..., description="Primary predicted class code")
    predicted_class_name: str = Field(..., description="Primary clinical diagnostic name")
    confidence_score: float = Field(..., description="Top class softmax output probability")
    top_predictions: List[TopPrediction] = Field(..., description="Top-3 diagnostic predictions")
    class_probabilities: Dict[str, float] = Field(default_factory=dict, description="Full softmax distribution across all dataset classes")
    image_quality: ImageQualitySchema = Field(..., description="Automated image quality heuristic evaluation")
    inference_time_ms: float = Field(..., description="Inference latency in milliseconds")
    model_version: str = Field(..., description="Model architecture and version")
    original_image_base64: Optional[str] = Field(None, description="Base64 encoded original uploaded image")
    explainability: Optional[GradCAMVisualization] = Field(None, description="Grad-CAM and segmentation explainability")
    clinical_review: Optional[ClinicalReviewSchema] = Field(None, description="Automated clinical screening evaluation")
    patient_info: Optional[PatientInfoSchema] = Field(None, description="Patient account details if submitted by patient")
    doctor_verification: Optional[DoctorVerificationSchema] = Field(None, description="Doctor referral and clinical verification status")
    disclaimer: str = Field(
        default=(
            "DermAI is an educational research prototype for skin-lesion image classification. "
            "Its predictions are based on dataset classes and statistical correlations; they may be inaccurate. "
            "DermAI is not a diagnostic tool and must not replace professional medical assessment by a qualified dermatologist."
        ),
        description="Mandatory medical and academic research disclaimer"
    )


class AnalysisSummary(BaseModel):
    """Brief summary item for prediction history listing."""
    analysis_id: str
    timestamp: str
    predicted_class: str
    predicted_class_name: str
    confidence_score: float
    quality_status: str
    inference_time_ms: float
    model_version: str


class ModelStatusResponse(BaseModel):
    """Model status and availability report."""
    is_loaded: bool
    model_name: str
    model_version: str
    checkpoint_path: str
    device: str
    num_classes: int
    supported_classes: List[str]
    message: str


class EvaluationMetricsResponse(BaseModel):
    """Evaluation metrics on held-out test split."""
    is_available: bool
    evaluation_dataset: str
    model_architecture: str
    overall_accuracy: Optional[float] = None
    balanced_accuracy: Optional[float] = None
    macro_f1: Optional[float] = None
    weighted_f1: Optional[float] = None
    per_class_metrics: Optional[Dict[str, Dict[str, float]]] = None
    confusion_matrix: Optional[List[List[int]]] = None
    classes: Optional[List[str]] = None
    message: Optional[str] = None

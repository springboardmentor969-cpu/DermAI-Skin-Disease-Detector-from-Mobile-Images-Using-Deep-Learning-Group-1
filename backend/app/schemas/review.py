"""
Clinical review schemas for expert diagnostic reviews, pending triage queues, and clinician metrics.
"""

from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, ConfigDict, model_validator


class ClinicalReviewCreate(BaseModel):
    notes: Optional[str] = Field(None, description="Clinical evaluation and dermoscopy notes")
    confirmed_class: str = Field(..., max_length=10, description="Confirmed disease class code (e.g. mel, nv, bcc)")
    overridden: bool = Field(False, description="Whether the clinician overrode the AI's top prediction")


class CaseReviewCreate(BaseModel):
    """Flexible payload accepting either image-review fields or explicit case-review fields."""
    clinician_note: Optional[str] = Field(None, description="Clinician written comment or observation")
    clinician_confirmation: Optional[str] = Field(None, description="Confirmation label: 'confirmed' or 'overridden'")
    confirmed_class: Optional[str] = Field(None, max_length=20, description="Confirmed or overridden class code")
    overridden: Optional[bool] = Field(None, description="Whether the AI prediction was overridden")

    @model_validator(mode="before")
    @classmethod
    def normalize_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            # Support `notes` alias for `clinician_note`
            if "notes" in data and data.get("clinician_note") is None:
                data["clinician_note"] = data.get("notes")
            # Derive `overridden` / `clinician_confirmation` symmetrically
            conf = data.get("clinician_confirmation")
            ovr = data.get("overridden")
            if conf is not None and ovr is None:
                data["overridden"] = str(conf).strip().lower() == "overridden"
            elif ovr is not None and conf is None:
                data["clinician_confirmation"] = "overridden" if bool(ovr) else "confirmed"
            elif conf is None and ovr is None:
                data["clinician_confirmation"] = "confirmed"
                data["overridden"] = False
        return data


class CaseReviewResponse(BaseModel):
    case_id: int
    status: str
    clinician_id: Optional[int] = None
    clinician_name: Optional[str] = None
    clinician_role: Optional[str] = None
    clinician_note: Optional[str] = None
    clinician_confirmation: Optional[str] = None
    clinician_confirmed_class: Optional[str] = None
    clinician_confirmed_class_name: Optional[str] = None
    overridden: bool = False
    reviewed_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class ClinicalReviewResponse(BaseModel):
    id: int
    image_id: int
    clinician_id: int
    notes: Optional[str] = None
    confirmed_class: str
    confirmed_class_name: Optional[str] = None
    overridden: bool = False
    created_at: datetime
    clinician_name: Optional[str] = None
    clinician_role: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)


class PendingReviewItem(BaseModel):
    image_id: int
    case_id: int
    patient_id: Optional[int] = None
    patient_name: str
    captured_at: datetime
    storage_key: str
    predicted_class: Optional[str] = None
    predicted_class_name: Optional[str] = None
    confidence: Optional[float] = None
    risk_level: Optional[str] = None
    top_n: Optional[List[Dict[str, Any]]] = None


class ClinicianStatsResponse(BaseModel):
    total_cases_reviewed: int
    pending_review: int
    ai_accuracy: float
    overrides_this_week: int


class ClinicianCaseItem(BaseModel):
    image_id: int
    case_id: int
    patient_name: str
    storage_key: str
    predicted_class: str
    predicted_class_name: str
    confidence: float
    risk_level: str
    date: datetime
    reviewed: bool
    confirmed_class: Optional[str] = None
    confirmed_class_name: Optional[str] = None
    overridden: bool = False
    notes: Optional[str] = None
    review_id: Optional[int] = None

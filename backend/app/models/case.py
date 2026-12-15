"""
Case model representing a clinical screening submission for a patient.
"""

from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, Index
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from app.database import Base


class Case(Base):
    __tablename__ = "cases"
    __table_args__ = (
        Index("ix_cases_patient_id_created_at_desc", "patient_id", "created_at"),
    )

    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(Integer, ForeignKey("patients.id", ondelete="CASCADE"), nullable=False, index=True)
    created_by = Column(Integer, ForeignKey("users.id", ondelete="RESTRICT"), nullable=False, index=True)
    body_location = Column(String(100), nullable=False)  # e.g., "Left Forearm", "Back", "Cheek"
    status = Column(String(50), default="submitted", nullable=False)  # submitted, reviewing, flagged, reviewed, completed
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    # Clinician Review Fields
    clinician_note = Column(Text, nullable=True)
    clinician_confirmation = Column(String(50), nullable=True)  # "confirmed" or "overridden"
    clinician_confirmed_class = Column(String(20), nullable=True)
    clinician_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    reviewed_at = Column(DateTime(timezone=True), nullable=True)
    gradcam_url = Column(String(500), nullable=True)

    # Relationships
    patient = relationship("Patient", back_populates="cases")
    creator = relationship("User", back_populates="created_cases", foreign_keys=[created_by])
    clinician = relationship("User", foreign_keys=[clinician_id])
    images = relationship("Image", back_populates="case", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Case id={self.id} patient_id={self.patient_id} status={self.status}>"

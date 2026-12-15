"""
Notification service helpers for creating patient review notifications and clinician risk alerts.
"""

from datetime import datetime, timezone
from typing import Optional
from sqlalchemy.orm import Session

from app.models.case import Case
from app.models.notification import Notification, NotificationType
from app.models.user import User, UserRole


def _format_doctor_name(user: User) -> str:
    raw = (user.full_name or user.email or "Clinician").strip()
    if raw.lower().startswith("dr.") or raw.lower().startswith("dr "):
        return raw
    return f"Dr. {raw}"


def create_notification(
    db: Session,
    user_id: int,
    message: str,
    notification_type: NotificationType = NotificationType.SYSTEM,
    case_id: Optional[int] = None,
    commit: bool = True,
) -> Notification:
    """Create and persist a Notification record."""
    notif = Notification(
        user_id=user_id,
        case_id=case_id,
        type=notification_type,
        message=message,
        is_read=False,
        created_at=datetime.now(timezone.utc),
    )
    db.add(notif)
    if commit:
        db.commit()
        db.refresh(notif)
    return notif


def notify_review_complete(
    db: Session,
    case: Case,
    clinician_user: User,
    prediction_label: str,
) -> Optional[Notification]:
    """
    Create a review_complete notification for the patient who owns the case.
    Format: "Dr. [name] has reviewed your Case #[id] — [prediction]"
    """
    if not case or not case.created_by:
        return None

    doctor_name = _format_doctor_name(clinician_user)
    message = f"{doctor_name} has reviewed your Case #{case.id} \u2014 {prediction_label}"
    return create_notification(
        db=db,
        user_id=case.created_by,
        case_id=case.id,
        notification_type=NotificationType.REVIEW_COMPLETE,
        message=message,
        commit=True,
    )


def notify_high_risk_clinicians(
    db: Session,
    case_id: int,
) -> int:
    """
    Create a risk_alert notification for every clinician account when a HIGH risk case
    is submitted/analyzed by a patient.
    Format: "High risk case #[id] requires urgent review"
    """
    clinicians = db.query(User).filter(User.role == UserRole.CLINICIAN).all()
    if not clinicians:
        return 0

    message = f"High risk case #{case_id} requires urgent review"
    created_count = 0
    now = datetime.now(timezone.utc)

    for clinician in clinicians:
        db.add(
            Notification(
                user_id=clinician.id,
                case_id=case_id,
                type=NotificationType.RISK_ALERT,
                message=message,
                is_read=False,
                created_at=now,
            )
        )
        created_count += 1

    db.commit()
    return created_count

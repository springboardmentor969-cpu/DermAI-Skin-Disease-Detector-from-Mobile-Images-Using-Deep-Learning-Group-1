"""
Notification model for real-time clinician alerts and patient review updates.
"""

import enum
from datetime import datetime, timezone
from sqlalchemy import Column, Integer, Text, Boolean, DateTime, ForeignKey, Enum as SAEnum
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from app.database import Base


class NotificationType(str, enum.Enum):
    REVIEW_COMPLETE = "review_complete"
    NEW_CASE_ASSIGNED = "new_case_assigned"
    RISK_ALERT = "risk_alert"
    SYSTEM = "system"


class Notification(Base):
    __tablename__ = "notifications"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    case_id = Column(Integer, ForeignKey("cases.id", ondelete="CASCADE"), nullable=True, index=True)
    type = Column(
        SAEnum(
            NotificationType,
            values_callable=lambda obj: [e.value for e in obj],
            name="notificationtype",
        ),
        default=NotificationType.SYSTEM,
        nullable=False,
    )
    message = Column(Text, nullable=False)
    is_read = Column(Boolean, default=False, server_default="false", nullable=False, index=True)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
        nullable=False,
    )

    user = relationship("User", backref="notifications")
    case = relationship("Case", backref="notifications")

    def __repr__(self):
        return f"<Notification id={self.id} user_id={self.user_id} type={self.type} is_read={self.is_read}>"

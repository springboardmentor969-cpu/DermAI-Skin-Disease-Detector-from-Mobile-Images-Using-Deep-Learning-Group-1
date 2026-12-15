"""
Pydantic schemas for real-time notifications.
"""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field
from app.models.notification import NotificationType


class NotificationCreate(BaseModel):
    user_id: int = Field(..., description="Recipient user ID")
    case_id: Optional[int] = Field(None, description="Related screening case ID")
    type: NotificationType = Field(default=NotificationType.SYSTEM, description="Notification category")
    message: str = Field(..., min_length=1, description="Notification display text")


class NotificationResponse(BaseModel):
    id: int
    user_id: int
    case_id: Optional[int] = None
    type: NotificationType
    message: str
    is_read: bool
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class NotificationReadAllResponse(BaseModel):
    updated: int
    status: str = "ok"

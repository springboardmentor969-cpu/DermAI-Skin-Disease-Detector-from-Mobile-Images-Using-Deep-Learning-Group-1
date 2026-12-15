"""
Real-time Notification Router for DermAI.

Endpoints:
- POST  /notifications/           Create a notification (internal / authenticated)
- GET   /notifications/           List current user's notifications (newest first)
- PATCH /notifications/read-all   Mark all current user's notifications as read
- PATCH /notifications/{id}/read  Mark a specific notification as read
"""

from typing import List
from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.database import get_db
from app.dependencies import get_current_user
from app.models.case import Case
from app.models.notification import Notification
from app.models.user import User
from app.schemas.notification import (
    NotificationCreate,
    NotificationResponse,
    NotificationReadAllResponse,
)
from app.services.notification_service import create_notification

router = APIRouter(prefix="/notifications", tags=["Notifications"])


@router.post(
    "/",
    response_model=NotificationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a notification",
    description="Creates a new notification record for a target user.",
)
def create_notification_endpoint(
    payload: NotificationCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    recipient = db.query(User).filter(User.id == payload.user_id).first()
    if not recipient:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Recipient user with ID {payload.user_id} not found.",
        )

    if payload.case_id is not None:
        case = db.query(Case).filter(Case.id == payload.case_id).first()
        if not case:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Case with ID {payload.case_id} not found.",
            )

    return create_notification(
        db=db,
        user_id=payload.user_id,
        case_id=payload.case_id,
        notification_type=payload.type,
        message=payload.message,
        commit=True,
    )


@router.get(
    "/",
    response_model=List[NotificationResponse],
    summary="Fetch current user's notifications",
    description="Returns notifications for the authenticated user ordered by created_at descending.",
)
def list_notifications(
    response: Response,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    notifications = (
        db.query(Notification)
        .filter(Notification.user_id == current_user.id)
        .order_by(desc(Notification.created_at), desc(Notification.id))
        .all()
    )
    unread_count = sum(1 for n in notifications if not n.is_read)
    response.headers["X-Unread-Count"] = str(unread_count)
    return notifications


@router.patch(
    "/read-all",
    response_model=NotificationReadAllResponse,
    summary="Mark all notifications as read",
    description="Marks every unread notification belonging to the current user as read.",
)
def mark_all_notifications_read(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    updated = (
        db.query(Notification)
        .filter(Notification.user_id == current_user.id, Notification.is_read == False)
        .update({Notification.is_read: True}, synchronize_session=False)
    )
    db.commit()
    return NotificationReadAllResponse(updated=int(updated or 0), status="ok")


@router.patch(
    "/{notification_id}/read",
    response_model=NotificationResponse,
    summary="Mark a notification as read",
    description="Marks a single notification belonging to the current user as read.",
)
def mark_notification_read(
    notification_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    notification = db.query(Notification).filter(Notification.id == notification_id).first()
    if not notification:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Notification with ID {notification_id} not found.",
        )

    if notification.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: You can only modify your own notifications.",
        )

    notification.is_read = True
    db.commit()
    db.refresh(notification)
    return notification

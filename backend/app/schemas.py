from datetime import datetime
from typing import Optional

from pydantic import BaseModel, EmailStr

from .models import Role


class UserCreate(BaseModel):
    email: EmailStr
    full_name: str
    password: str
    request_clinician: bool = False


class UserOut(BaseModel):
    id: int
    email: EmailStr
    full_name: str
    role: Role
    requested_role: Optional[str] = None
    phone: Optional[str] = None
    organization: Optional[str] = None
    last_login_at: Optional[datetime] = None
    created_at: datetime

    class Config:
        from_attributes = True


class Token(BaseModel):
    access_token: str
    refresh_token: Optional[str] = None
    token_type: str = "bearer"


class RefreshIn(BaseModel):
    refresh_token: str


class ProfilePatch(BaseModel):
    full_name: Optional[str] = None
    phone: Optional[str] = None
    organization: Optional[str] = None


class ChangePasswordIn(BaseModel):
    current_password: str
    new_password: str


class ForgotIn(BaseModel):
    email: str


class ResetIn(BaseModel):
    token: str
    new_password: str
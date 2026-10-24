from datetime import datetime

from pydantic import BaseModel, EmailStr, Field

from .models import Role


class UserCreate(BaseModel):
    email: EmailStr
    full_name: str
    password: str = Field(min_length=8)
    role: Role = Role.patient


class UserOut(BaseModel):
    id: int
    email: EmailStr
    full_name: str
    role: Role
    created_at: datetime

    class Config:
        from_attributes = True


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
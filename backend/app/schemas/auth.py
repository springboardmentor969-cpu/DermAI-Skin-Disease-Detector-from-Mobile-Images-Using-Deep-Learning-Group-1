"""Pydantic schemas for user authentication and role management."""

from typing import List, Optional
from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    """User credentials for logging in."""
    identifier: str = Field(..., description="Username or email address")
    password: str = Field(..., min_length=4, description="Plaintext password")
    role: Optional[str] = Field(None, description="Optional expected role ('patient' or 'doctor')")


class RegisterRequest(BaseModel):
    """Payload to register a new patient or doctor account."""
    username: str = Field(..., min_length=3, max_length=50, description="Unique username")
    email: str = Field(..., min_length=5, description="Valid contact email")
    password: str = Field(..., min_length=6, description="Password (min 6 characters)")
    role: str = Field("patient", description="Account role ('patient' or 'doctor')")
    full_name: str = Field(..., min_length=2, description="Display name or full legal name")
    medical_id: Optional[str] = Field(None, description="License number for doctors, or Patient ID")
    specialization: Optional[str] = Field(None, description="Medical specialty or department")
    hospital: Optional[str] = Field(None, description="Affiliated clinic, hospital, or practice")


class UserResponse(BaseModel):
    """Safe user profile response without credentials."""
    id: str
    username: str
    email: str
    role: str
    full_name: str
    medical_id: Optional[str] = None
    specialization: Optional[str] = None
    hospital: Optional[str] = None
    created_at: Optional[str] = None


class AuthResponse(BaseModel):
    """Authentication outcome containing user info and bearer session token."""
    token: str
    user: UserResponse
    message: str


class DemoAccount(BaseModel):
    """Demo login profile for quick testing."""
    role: str
    email: str
    password: str
    full_name: str
    medical_id: Optional[str] = None
    specialization: Optional[str] = None
    description: str

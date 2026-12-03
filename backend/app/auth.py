import os
import secrets
from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from . import models, schemas
from .database import get_db
from .security import (RESET_TOKEN_MINUTES, create_access_token,
                       create_refresh_token, get_current_user, hash_password,
                       hash_token, password_problems, revoke_all_tokens,
                       verify_password)

router = APIRouter(prefix="/auth", tags=["auth"])

# No email service is connected, so in demo mode the reset code is returned in the
# response (and printed in this terminal). Set EXPOSE_RESET_TOKEN=0 to turn that off.
EXPOSE_RESET_TOKEN = os.getenv("EXPOSE_RESET_TOKEN", "1") == "1"


def audit(db: Session, user_id, action: str, detail: str = ""):
    db.add(models.AuditLog(user_id=user_id, action=action, detail=detail))
    db.commit()


def check_password(password: str):
    problems = password_problems(password)
    if problems:
        raise HTTPException(400, "Password needs " + ", ".join(problems))


def issue_tokens(db: Session, user: models.User) -> schemas.Token:
    return schemas.Token(access_token=create_access_token(user.id, user.role.value),
                         refresh_token=create_refresh_token(db, user))


@router.post("/register", response_model=schemas.UserOut, status_code=201)
def register(data: schemas.UserCreate, db: Session = Depends(get_db)):
    email = data.email.lower()
    if not data.full_name.strip():
        raise HTTPException(400, "Full name is required")
    check_password(data.password)
    if db.query(models.User).filter_by(email=email).first():
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Email already registered")
    # Public registration always creates a patient. Clinician access is a
    # request that an administrator must approve.
    user = models.User(email=email, full_name=data.full_name.strip(),
                       hashed_password=hash_password(data.password),
                       role=models.Role.patient,
                       requested_role="clinician" if data.request_clinician else None)
    db.add(user)
    db.commit()
    db.refresh(user)
    audit(db, user.id, "register",
          user.email + (" (clinician access requested)" if data.request_clinician else ""))
    return user


@router.post("/login", response_model=schemas.Token)
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.query(models.User).filter_by(email=form.username.lower()).first()
    if not user or not verify_password(form.password, user.hashed_password):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Wrong email or password")
    if not user.is_active:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This account has been disabled")
    user.last_login_at = datetime.utcnow()
    db.commit()
    audit(db, user.id, "login", user.email)
    return issue_tokens(db, user)


@router.post("/refresh", response_model=schemas.Token)
def refresh(data: schemas.RefreshIn, db: Session = Depends(get_db)):
    row = db.query(models.RefreshToken).filter_by(
        token_hash=hash_token(data.refresh_token)).first()
    if not row or row.revoked or row.expires_at < datetime.utcnow():
        raise HTTPException(401, "Session expired, please log in again")
    user = db.get(models.User, row.user_id)
    if user is None or not user.is_active:
        raise HTTPException(401, "Session expired, please log in again")
    row.revoked = True                      # rotation: each refresh token works once
    db.commit()
    return issue_tokens(db, user)


@router.post("/logout")
def logout(data: schemas.RefreshIn, db: Session = Depends(get_db)):
    row = db.query(models.RefreshToken).filter_by(
        token_hash=hash_token(data.refresh_token)).first()
    if row and not row.revoked:
        row.revoked = True
        db.commit()
        audit(db, row.user_id, "logout", "")
    return {"ok": True}


@router.post("/logout-all")
def logout_all(db: Session = Depends(get_db),
               user: models.User = Depends(get_current_user)):
    revoke_all_tokens(db, user.id)
    audit(db, user.id, "logout_all", "all sessions ended")
    return {"ok": True}


@router.get("/me", response_model=schemas.UserOut)
def me(user: models.User = Depends(get_current_user)):
    return user


@router.patch("/me", response_model=schemas.UserOut)
def update_profile(data: schemas.ProfilePatch, db: Session = Depends(get_db),
                   user: models.User = Depends(get_current_user)):
    changes = data.model_dump(exclude_unset=True)
    if "full_name" in changes:
        name = (changes["full_name"] or "").strip()
        if not name:
            raise HTTPException(400, "Full name cannot be empty")
        user.full_name = name
    if "phone" in changes:
        user.phone = (changes["phone"] or "").strip() or None
    if "organization" in changes:
        user.organization = (changes["organization"] or "").strip() or None
    db.commit()
    db.refresh(user)
    audit(db, user.id, "update_profile", "")
    return user


@router.post("/change-password", response_model=schemas.Token)
def change_password(data: schemas.ChangePasswordIn, db: Session = Depends(get_db),
                    user: models.User = Depends(get_current_user)):
    if not verify_password(data.current_password, user.hashed_password):
        raise HTTPException(400, "Current password is incorrect")
    if data.new_password == data.current_password:
        raise HTTPException(400, "Choose a password different from the current one")
    check_password(data.new_password)
    user.hashed_password = hash_password(data.new_password)
    db.commit()
    revoke_all_tokens(db, user.id)          # signs out every other device
    audit(db, user.id, "change_password", "")
    return issue_tokens(db, user)


@router.post("/forgot-password")
def forgot_password(data: schemas.ForgotIn, db: Session = Depends(get_db)):
    out = {"message": "If that email is registered, a reset code has been issued."}
    user = db.query(models.User).filter_by(email=data.email.strip().lower()).first()
    if user and user.is_active:
        raw = secrets.token_urlsafe(24)
        db.add(models.PasswordReset(
            user_id=user.id, token_hash=hash_token(raw),
            expires_at=datetime.utcnow() + timedelta(minutes=RESET_TOKEN_MINUTES)))
        db.commit()
        print(f"[DermAI] Password reset code for {user.email}: {raw}")
        audit(db, user.id, "forgot_password", "reset code issued")
        if EXPOSE_RESET_TOKEN:
            out["reset_token"] = raw
    return out


@router.post("/reset-password")
def reset_password(data: schemas.ResetIn, db: Session = Depends(get_db)):
    row = db.query(models.PasswordReset).filter_by(
        token_hash=hash_token(data.token.strip())).first()
    if not row or row.used or row.expires_at < datetime.utcnow():
        raise HTTPException(400, "Reset code is invalid or has expired")
    check_password(data.new_password)
    user = db.get(models.User, row.user_id)
    user.hashed_password = hash_password(data.new_password)
    row.used = True
    db.commit()
    revoke_all_tokens(db, user.id)
    audit(db, user.id, "reset_password", "")
    return {"ok": True}
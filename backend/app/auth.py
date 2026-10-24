from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from . import models, schemas
from .database import get_db
from .security import (create_access_token, get_current_user, hash_password,
                       verify_password)

router = APIRouter(prefix="/auth", tags=["auth"])


def audit(db: Session, user_id, action: str, detail: str = ""):
    db.add(models.AuditLog(user_id=user_id, action=action, detail=detail))
    db.commit()


@router.post("/register", response_model=schemas.UserOut, status_code=201)
def register(data: schemas.UserCreate, db: Session = Depends(get_db)):
    if db.query(models.User).filter_by(email=data.email).first():
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Email already registered")
    # Demo only: self-registration is limited to non-admin roles
    if data.role == models.Role.admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Cannot self-register as admin")
    user = models.User(email=data.email, full_name=data.full_name,
                       hashed_password=hash_password(data.password), role=data.role)
    db.add(user)
    db.commit()
    db.refresh(user)
    audit(db, user.id, "register", user.email)
    return user


@router.post("/login", response_model=schemas.Token)
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.query(models.User).filter_by(email=form.username).first()
    if not user or not verify_password(form.password, user.hashed_password):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Wrong email or password")
    audit(db, user.id, "login", user.email)
    return schemas.Token(access_token=create_access_token(user.id, user.role.value))


@router.get("/me", response_model=schemas.UserOut)
def me(user: models.User = Depends(get_current_user)):
    return user
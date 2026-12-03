from app import models
from app.database import Base, SessionLocal, engine
from app.security import hash_password

Base.metadata.create_all(bind=engine)

USERS = [
    ("patient@demo.com", "Demo Patient", "patient"),
    ("doctor@demo.com", "Dr Demo", "clinician"),
    ("admin@demo.com", "Demo Admin", "admin"),
    ("researcher@demo.com", "Demo Researcher", "researcher"),
    ("mlengineer@demo.com", "Demo ML Engineer", "ml_engineer"),
]
PASSWORD = "demo12345"   # lowercase letters and digits

db = SessionLocal()
for email, name, role in USERS:
    if not db.query(models.User).filter_by(email=email).first():
        db.add(models.User(email=email, full_name=name,
                           hashed_password=hash_password(PASSWORD),
                           role=models.Role(role)))
db.commit()
print("Demo accounts ready (password: demo12345):")
for email, _, role in USERS:
    print(" ", role.ljust(12), email)
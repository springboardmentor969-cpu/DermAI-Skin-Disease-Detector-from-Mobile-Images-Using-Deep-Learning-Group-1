from fastapi import FastAPI

from . import models
from .auth import router as auth_router
from .database import Base, engine

Base.metadata.create_all(bind=engine)

app = FastAPI(title="DermAI API",
              description="AI-assisted skin image analysis. Not a medical diagnosis.")
app.include_router(auth_router)


@app.get("/health")
def health():
    return {"status": "ok"}
from fastapi import FastAPI

from .import models
from .auth import router as auth_router
from .database import Base, engine
from .cases import router as cases_router
Base.metadata.create_all(bind=engine)

app = FastAPI(title="DermAI API",
              description="AI-assisted skin image analysis. Not a medical diagnosis.")
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(auth_router)
app.include_router(cases_router)

@app.get("/health")
def health():
    return {"status": "ok"}
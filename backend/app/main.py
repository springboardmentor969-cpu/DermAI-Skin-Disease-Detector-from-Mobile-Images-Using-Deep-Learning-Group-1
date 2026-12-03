from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .notifications import router as notifications_router
from . import models
from .analyze import router as analyze_router
from .auth import router as auth_router
from .cases import router as cases_router
from .database import Base, engine
from .research import router as research_router
from .roles import router as roles_router
from .reports import router as reports_router

Base.metadata.create_all(bind=engine)

app = FastAPI(title="DermAI API",
              description="AI-assisted skin image analysis. Not a medical diagnosis.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Lesion-Found"],
)

app.include_router(auth_router)
app.include_router(cases_router)
app.include_router(analyze_router)
app.include_router(roles_router)
app.include_router(research_router)
app.include_router(reports_router)
app.include_router(notifications_router)


@app.get("/health")
def health():
    return {"status": "ok"}
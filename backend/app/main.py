"""FastAPI application entry point for DermAI."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.config import settings
from backend.app.database.repository import init_db
from backend.app.api.routes import router as api_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager: initialize database and load model runtime."""
    print("[*] Starting DermAI Backend Service...")
    # Initialize SQLite database tables
    try:
        init_db()
        print("[+] SQLite database initialized.")
    except Exception as e:
        print(f"[!] Warning during DB initialization: {e}")

    # Yield control to FastAPI app
    yield

    print("[*] Shutting down DermAI Backend Service...")


app = FastAPI(
    title="DermAI: Skin Lesion Analysis Platform",
    description=(
        "Research prototype API for dermatoscopic skin lesion classification using deep transfer learning. "
        "Predictions are strictly educational and preliminary; this service does not replace certified clinical evaluation."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Configure Cross-Origin Resource Sharing (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API Router
app.include_router(api_router, prefix="/api")


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global catch-all exception handler to avoid exposing raw stack traces."""
    # Log internally
    print(f"[!] Unhandled Server Error on {request.url.path}: {str(exc)}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "InternalServerError",
            "detail": "An unexpected error occurred while processing the request. Please check application logs.",
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    )

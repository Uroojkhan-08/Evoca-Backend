"""
EVOCA — FastAPI Application Entry Point

Startup sequence:
  1. Configure structured logging
  2. Create DB tables (dev only)
  3. Mount static file server for local uploads
  4. Register all API routers
  5. Add CORS, rate limiting, error handling middleware
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path
import structlog
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.core.config import settings
from app.core.database import create_all_tables

# ── Structured Logging ────────────────────────────────────────
structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.stdlib.add_log_level,
        structlog.dev.ConsoleRenderer() if settings.DEBUG
        else structlog.processors.JSONRenderer(),
    ],
)
log = structlog.get_logger(__name__)


# ── Lifespan (startup / shutdown) ────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("evoca_starting", env=settings.APP_ENV, version="1.0.0")

    # Create upload directories
    Path(settings.LOCAL_STORAGE_PATH).mkdir(parents=True, exist_ok=True)
    for sub in ("photo", "audio", "face"):
        Path(settings.LOCAL_STORAGE_PATH, sub).mkdir(exist_ok=True)

    # Create DB tables in dev
    if settings.is_development:
        await create_all_tables()
        log.info("db_ready")

    # Pre-warm vector DB connection
    try:
        from app.services.vector_db import get_vector_db
        get_vector_db()
        log.info("vector_db_ready", backend=settings.VECTOR_DB_BACKEND)
    except Exception as exc:
        log.warning("vector_db_init_failed", error=str(exc))

    log.info("evoca_ready", host=settings.APP_HOST, port=settings.APP_PORT)
    yield

    log.info("evoca_shutdown")


# ── App ───────────────────────────────────────────────────────
app = FastAPI(
    title="EVOCA API",
    description="""
## EVOCA — Alzheimer's Memory Assistant Backend

### Architecture
Based on the dual architectural diagrams:

- **Face Detection & Recognition** — OpenCV + DeepFace (CNN/Facenet512)
- **Image-to-Text** — Qwen VL (vision language model)
- **Speech-to-Text** — OpenAI Whisper
- **Vector Database** — IrisDB (production) / ChromaDB (dev)
- **Memory DB** — PostgreSQL + IrisDB (keeps track of memories)
- **People DB** — PostgreSQL + IrisDB (family/friends info + face embeddings)
- **Chatbot** — GPT-4o with RAG + Prompt Engineering
- **Research Module** — Longitudinal Memory Degradation Analysis

### Flow
```
User (photo + voice)
  ├─ Face Detection → Who is in this photo?
  ├─ Qwen VL → What is happening in this photo?
  └─ Whisper → What did the user say?
       ↓
  Combined text → OpenAI Embedding → IrisDB
       ↓
  Chatbot queries IrisDB → GPT-4o answers
```
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


# ── CORS ──────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Static Files (dev — serve uploaded media) ─────────────────
if settings.USE_LOCAL_STORAGE:
    app.mount(
        "/media",
        StaticFiles(directory=settings.LOCAL_STORAGE_PATH),
        name="media",
    )


# ── Global Error Handlers ────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    log.error("unhandled_exception", path=request.url.path, error=str(exc))
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An internal server error occurred."},
    )


# ── Routers ───────────────────────────────────────────────────
from app.api.routes.auth import router as auth_router
from app.api.routes.memories import router as memories_router
from app.api.routes.people import router as people_router
from app.api.routes.chat_profile_research import (
    chat_router, profile_router, research_router
)

API_V1 = "/api/v1"

app.include_router(auth_router,      prefix=API_V1)
app.include_router(memories_router,  prefix=API_V1)
app.include_router(people_router,    prefix=API_V1)
app.include_router(chat_router,      prefix=API_V1)
app.include_router(profile_router,   prefix=API_V1)
app.include_router(research_router,  prefix=API_V1)


# ── Health Check ─────────────────────────────────────────────
@app.get("/health", tags=["Health"])
async def health():
    return {
        "status": "healthy",
        "app": settings.APP_NAME,
        "env": settings.APP_ENV,
        "version": "1.0.0",
    }


@app.get("/", tags=["Health"])
async def root():
    return {
        "message": "EVOCA API is running.",
        "docs": "/docs",
        "health": "/health",
    }

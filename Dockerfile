# ─────────────────────────────────────────────────────────────
# EVOCA — Dockerfile (multi-stage)
# Stage: base  → shared Python deps
# Stage: api   → FastAPI server
# Stage: worker → Celery AI worker (heavier deps)
# ─────────────────────────────────────────────────────────────

FROM python:3.11-slim AS base

# System dependencies for OpenCV, audio, etc.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create upload directories
RUN mkdir -p uploads/photo uploads/audio uploads/face

# ── API Stage ─────────────────────────────────────────────────
FROM base AS api
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ── Worker Stage (includes ML model downloads) ────────────────
FROM base AS worker
# Pre-download Whisper model at build time
RUN python -c "import whisper; whisper.load_model('base')" || true
CMD ["celery", "-A", "app.workers.tasks.celery_app", "worker", \
     "--loglevel=info", "--queues=ai_pipeline,research", "--concurrency=2"]

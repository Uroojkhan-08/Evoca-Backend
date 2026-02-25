"""
EVOCA — Celery Task Queue

Heavy AI tasks (Whisper, Qwen, Face Recognition, Embedding)
run asynchronously so the API returns immediately with 202 Accepted.

Task flow:
  POST /memories/upload
    → API saves Memory record with status="pending"
    → API dispatches process_memory_task.delay(memory_id)
    → API returns 202 to client
  
  [Celery worker picks up task]
    → process_memory_task runs full AI pipeline
    → Updates Memory record: status="complete", fills all AI fields
    → Client polls GET /memories/{id} until status="complete"
    → OR WebSocket push (future enhancement)
"""
from celery import Celery
import structlog

from app.core.config import settings

log = structlog.get_logger(__name__)

# ── Celery App ─────────────────────────────────────────────
celery_app = Celery(
    "evoca",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    worker_max_tasks_per_child=50,    # Restart worker after 50 tasks (memory leak prevention)
    task_soft_time_limit=300,         # 5 min soft limit
    task_time_limit=600,              # 10 min hard limit
    task_routes={
        "app.workers.tasks.process_memory_task": {"queue": "ai_pipeline"},
        "app.workers.tasks.register_person_face_task": {"queue": "ai_pipeline"},
        "app.workers.tasks.run_research_analysis_task": {"queue": "research"},
    },
)


@celery_app.task(
    name="app.workers.tasks.process_memory_task",
    bind=True,
    max_retries=2,
    default_retry_delay=30,
)
def process_memory_task(self, memory_id: str, user_id: str):
    """
    Full AI pipeline for a newly uploaded memory.
    Runs in Celery worker process.
    """
    import asyncio
    from app.workers._task_helpers import run_memory_pipeline

    log.info("task_process_memory_start", memory_id=memory_id, task_id=self.request.id)
    try:
        asyncio.run(run_memory_pipeline(memory_id, user_id))
        log.info("task_process_memory_done", memory_id=memory_id)
    except Exception as exc:
        log.error("task_process_memory_failed", memory_id=memory_id, error=str(exc))
        try:
            self.retry(exc=exc)
        except self.MaxRetriesExceededError:
            asyncio.run(_mark_memory_failed(memory_id, str(exc)))


@celery_app.task(
    name="app.workers.tasks.register_person_face_task",
    bind=True,
    max_retries=2,
)
def register_person_face_task(self, person_id: str, user_id: str, face_photo_url: str):
    """
    Extract and store face embedding for a new person.
    """
    import asyncio
    from app.workers._task_helpers import run_face_registration

    log.info("task_register_face_start", person_id=person_id)
    try:
        asyncio.run(run_face_registration(person_id, user_id, face_photo_url))
        log.info("task_register_face_done", person_id=person_id)
    except Exception as exc:
        log.error("task_register_face_failed", person_id=person_id, error=str(exc))
        try:
            self.retry(exc=exc)
        except self.MaxRetriesExceededError:
            pass


@celery_app.task(
    name="app.workers.tasks.run_research_analysis_task",
)
def run_research_analysis_task(user_id: str):
    """
    Periodic longitudinal memory analysis.
    Triggered by Celery Beat (daily cron).
    """
    import asyncio
    from app.workers._task_helpers import run_research_analysis

    log.info("task_research_analysis_start", user_id=user_id)
    asyncio.run(run_research_analysis(user_id))


async def _mark_memory_failed(memory_id: str, error: str):
    from app.core.database import AsyncSessionLocal
    from app.models.user import Memory
    from sqlalchemy import select

    async with AsyncSessionLocal() as db:
        result = await db.execute(select(Memory).where(Memory.id == memory_id))
        memory = result.scalar_one_or_none()
        if memory:
            memory.processing_status = "failed"
            memory.processing_error = error
            await db.commit()

"""
EVOCA — Chat, Profile & Research Routes

Chat:
  POST  /chat            — Send a message, get AI response (RAG)
  GET   /chat/history    — Full conversation history
  DELETE /chat/history   — Clear all chat history

Profile:
  GET   /profile         — Get full patient profile
  PATCH /profile         — Update profile info
  POST  /profile/photo   — Upload profile photo

Research:
  GET   /research        — Longitudinal analysis history
  POST  /research/trigger — Manual trigger (dev/testing)
"""
from fastapi import APIRouter, Depends, HTTPException, status, UploadFile, File, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
import structlog

from app.core.database import get_db
from app.core.security import get_current_user
from app.models.user import User, MemoryResearch
from app.schemas.schemas import (
    ChatRequest, ChatResponse, ChatHistoryResponse,
    UserProfileResponse, UserProfileUpdateRequest,
    ResearchEntryResponse, OkResponse,
)
from app.services.chat_service import ChatService
from app.services.storage_service import StorageService

log = structlog.get_logger(__name__)


# ════════════════════════════════════════════════════════════
#  CHAT
# ════════════════════════════════════════════════════════════
chat_router = APIRouter(prefix="/chat", tags=["ChatBot"])


@chat_router.post(
    "",
    response_model=ChatResponse,
    summary="Send a message to EVOCA chatbot (GPT-4o + RAG)",
)
async def send_message(
    payload: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    This is the core RAG pipeline:
      1. Embeds user's question
      2. Retrieves relevant memories + people from IrisDB
      3. Sends context + history to GPT-4o
      4. Returns the response
      5. Saves both messages to chat history

    Example inputs:
      "Who am I?"
      "Who was at my birthday party last year?"
      "What did I do on my Bali vacation?"
      "Tell me about John Doe"
      "What medications do I take?"
    """
    return await ChatService.chat(
        user=current_user,
        message=payload.message,
        session_id=payload.session_id,
        db=db,
    )


@chat_router.get(
    "/history",
    response_model=ChatHistoryResponse,
    summary="Get full conversation history",
)
async def get_chat_history(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    from app.schemas.schemas import ChatMessageResponse
    messages, total = await ChatService.get_history(
        current_user.id, db, limit=limit, offset=offset
    )
    return ChatHistoryResponse(
        messages=[ChatMessageResponse.model_validate(m) for m in messages],
        total=total,
    )


@chat_router.delete(
    "/history",
    response_model=OkResponse,
    summary="Clear all chat history",
)
async def clear_chat_history(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    count = await ChatService.clear_history(current_user.id, db)
    return OkResponse(message=f"Cleared {count} messages.")


# ════════════════════════════════════════════════════════════
#  PROFILE
# ════════════════════════════════════════════════════════════
profile_router = APIRouter(prefix="/profile", tags=["Profile"])


@profile_router.get(
    "",
    response_model=UserProfileResponse,
    summary="Get the full patient profile",
)
async def get_profile(current_user: User = Depends(get_current_user)):
    return UserProfileResponse.model_validate(current_user)


@profile_router.patch(
    "",
    response_model=UserProfileResponse,
    summary="Update patient profile (name, city, medical conditions, medications...)",
)
async def update_profile(
    payload: UserProfileUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Update any profile field. Also updates the user's semantic embedding
    in IrisDB so the chatbot has accurate identity information.
    """
    update_data = payload.model_dump(exclude_unset=True)

    # Convert nested Pydantic models to dicts for JSON storage
    for key in ("medical_conditions", "medications"):
        if key in update_data and update_data[key] is not None:
            update_data[key] = [
                item.model_dump() if hasattr(item, "model_dump") else item
                for item in update_data[key]
            ]

    for field, value in update_data.items():
        setattr(current_user, field, value)

    # Re-embed profile for chatbot context
    from app.services.ai_pipeline import EmbeddingService
    from app.services.vector_db import get_vector_db, COLLECTIONS
    profile_text = _build_profile_text(current_user)
    embedding = await EmbeddingService.embed(profile_text)
    vdb = get_vector_db()
    await vdb.upsert(
        collection=COLLECTIONS["profiles"],
        doc_id=current_user.id,
        embedding=embedding,
        metadata={"user_id": current_user.id, "type": "profile"},
        text=profile_text,
    )

    await db.flush()
    log.info("profile_updated", user_id=current_user.id)
    return UserProfileResponse.model_validate(current_user)


@profile_router.post(
    "/photo",
    response_model=UserProfileResponse,
    summary="Upload a profile photo",
)
async def upload_profile_photo(
    photo: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    photo_url, _ = await StorageService.upload(
        photo, media_type="photo",
        user_id=current_user.id, entity_id=f"profile_{current_user.id}"
    )
    current_user.profile_photo_url = photo_url
    await db.flush()
    return UserProfileResponse.model_validate(current_user)


# ════════════════════════════════════════════════════════════
#  RESEARCH (Longitudinal Analysis)
# ════════════════════════════════════════════════════════════
research_router = APIRouter(prefix="/research", tags=["Research"])


@research_router.get(
    "",
    response_model=list[ResearchEntryResponse],
    summary="Get longitudinal memory analysis history (for caregivers/doctors)",
)
async def get_research_history(
    limit: int = Query(30, ge=1, le=365),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    from sqlalchemy import desc
    result = await db.execute(
        select(MemoryResearch)
        .where(MemoryResearch.user_id == current_user.id)
        .order_by(desc(MemoryResearch.assessment_date))
        .limit(limit)
    )
    entries = result.scalars().all()
    return [ResearchEntryResponse.model_validate(e) for e in entries]


@research_router.post(
    "/trigger",
    response_model=OkResponse,
    summary="Manually trigger a research analysis (dev/testing)",
)
async def trigger_research(current_user: User = Depends(get_current_user)):
    try:
        from app.workers.tasks import run_research_analysis_task
        run_research_analysis_task.delay(current_user.id)
        return OkResponse(message="Research analysis task queued.")
    except Exception:
        from app.workers._task_helpers import run_research_analysis
        import asyncio
        await run_research_analysis(current_user.id)
        return OkResponse(message="Research analysis completed inline.")


# ── Helper ───────────────────────────────────────────────────

def _build_profile_text(user: User) -> str:
    conditions = ", ".join(
        c.get("name", "") for c in (user.medical_conditions or [])
    )
    meds = ", ".join(
        m.get("name", "") for m in (user.medications or [])
    )
    return (
        f"Patient name: {user.full_name}. "
        f"City: {user.city or 'unknown'}. "
        f"Bio: {user.bio or ''}. "
        f"Medical conditions: {conditions or 'none listed'}. "
        f"Medications: {meds or 'none listed'}. "
        f"Emergency contact: {user.emergency_contact_name or 'not set'}."
    )

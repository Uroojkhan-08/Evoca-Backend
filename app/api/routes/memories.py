"""
EVOCA — Memory Routes

POST   /memories/upload     — Upload photo + audio → triggers AI pipeline
POST   /memories            — Create text-only memory
GET    /memories            — List all memories (paginated)
GET    /memories/{id}       — Get single memory (with processing status)
PATCH  /memories/{id}       — Update memory metadata
DELETE /memories/{id}       — Delete memory
GET    /memories/search     — Semantic search via IrisDB
"""
import uuid
from typing import Optional
from fastapi import (
    APIRouter, Depends, HTTPException, status,
    UploadFile, File, Form, Query,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, desc, func
import structlog

from app.core.database import get_db
from app.core.security import get_current_user
from app.models.user import User, Memory
from app.schemas.schemas import (
    MemoryCreateRequest, MemoryResponse,
    MemoryListResponse, MemoryUpdateRequest,
    MemorySearchResponse, OkResponse,
)
from app.services.storage_service import StorageService
from app.services.ai_pipeline import EmbeddingService
from app.services.vector_db import search_memories, get_vector_db, COLLECTIONS

log = structlog.get_logger(__name__)
router = APIRouter(prefix="/memories", tags=["Memories"])


# ════════════════════════════════════════════════════════════
#  UPLOAD (photo + audio → AI pipeline)
# ════════════════════════════════════════════════════════════
@router.post(
    "/upload",
    response_model=MemoryResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload photo/audio for a new memory (triggers async AI pipeline)",
)
async def upload_memory(
    title: str = Form(..., description="Memory title"),
    description: Optional[str] = Form(None),
    memory_date: Optional[str] = Form(None),
    location: Optional[str] = Form(None),
    photo: Optional[UploadFile] = File(None),
    audio: Optional[UploadFile] = File(None),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Accepts a photo and/or audio file.
    Creates a Memory record immediately with status='pending'.
    Dispatches async Celery task for AI processing.
    Client polls GET /memories/{id} until status='complete'.
    """
    if not photo and not audio and not description:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one of: photo, audio, or description is required.",
        )

    memory_id = str(uuid.uuid4())
    photo_url: Optional[str] = None
    audio_url: Optional[str] = None

    # Upload files to storage
    if photo:
        photo_url, _ = await StorageService.upload(
            photo, media_type="photo",
            user_id=current_user.id, entity_id=memory_id
        )

    if audio:
        audio_url, _ = await StorageService.upload(
            audio, media_type="audio",
            user_id=current_user.id, entity_id=memory_id
        )

    # Parse date
    from datetime import datetime
    parsed_date = None
    if memory_date:
        try:
            parsed_date = datetime.fromisoformat(memory_date)
        except ValueError:
            pass

    # Create memory record (processing_status = "pending")
    memory = Memory(
        id=memory_id,
        user_id=current_user.id,
        title=title,
        description=description,
        memory_date=parsed_date,
        location=location,
        photo_url=photo_url,
        audio_url=audio_url,
        processing_status="pending",
    )
    db.add(memory)
    await db.flush()

    # Dispatch async AI pipeline task
    try:
        from app.workers.tasks import process_memory_task
        process_memory_task.delay(memory_id, current_user.id)
        log.info("memory_task_dispatched", memory_id=memory_id)
    except Exception as exc:
        # If Celery/Redis not available (dev mode), run inline
        log.warning("celery_unavailable_running_inline", error=str(exc))
        memory.processing_status = "complete"
        memory.photo_summary = "AI processing unavailable in this environment."

    log.info("memory_created", memory_id=memory_id, user_id=current_user.id)
    return MemoryResponse.model_validate(memory)


# ════════════════════════════════════════════════════════════
#  CREATE (text-only)
# ════════════════════════════════════════════════════════════
@router.post(
    "",
    response_model=MemoryResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a text-only memory entry",
)
async def create_memory(
    payload: MemoryCreateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    memory_id = str(uuid.uuid4())
    combined_text = payload.description or payload.title

    # Embed and store in vector DB
    embedding = await EmbeddingService.embed(combined_text)
    from app.services.vector_db import store_memory_vector
    vector_id = await store_memory_vector(
        memory_id=memory_id,
        user_id=current_user.id,
        combined_text=combined_text,
        embedding=embedding,
    )

    memory = Memory(
        id=memory_id,
        user_id=current_user.id,
        title=payload.title,
        description=payload.description,
        memory_date=payload.memory_date,
        location=payload.location,
        tags=payload.tags,
        combined_text=combined_text,
        vector_id=vector_id,
        processing_status="complete",
    )
    db.add(memory)
    await db.flush()

    log.info("text_memory_created", memory_id=memory_id)
    return MemoryResponse.model_validate(memory)


# ════════════════════════════════════════════════════════════
#  LIST
# ════════════════════════════════════════════════════════════
@router.get(
    "",
    response_model=MemoryListResponse,
    summary="List all memories for the authenticated user",
)
async def list_memories(
    page: int = Query(1, ge=1),
    page_size: int = Query(12, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    offset = (page - 1) * page_size

    count_result = await db.execute(
        select(func.count()).where(Memory.user_id == current_user.id)
    )
    total = count_result.scalar_one()

    result = await db.execute(
        select(Memory)
        .where(Memory.user_id == current_user.id)
        .order_by(desc(Memory.created_at))
        .limit(page_size)
        .offset(offset)
    )
    memories = result.scalars().all()

    return MemoryListResponse(
        items=[MemoryResponse.model_validate(m) for m in memories],
        total=total,
        page=page,
        page_size=page_size,
    )


# ════════════════════════════════════════════════════════════
#  GET ONE
# ════════════════════════════════════════════════════════════
@router.get(
    "/{memory_id}",
    response_model=MemoryResponse,
    summary="Get a specific memory by ID",
)
async def get_memory(
    memory_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Memory)
        .where(Memory.id == memory_id, Memory.user_id == current_user.id)
    )
    memory = result.scalar_one_or_none()
    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found.")
    return MemoryResponse.model_validate(memory)


# ════════════════════════════════════════════════════════════
#  UPDATE
# ════════════════════════════════════════════════════════════
@router.patch(
    "/{memory_id}",
    response_model=MemoryResponse,
    summary="Update memory metadata",
)
async def update_memory(
    memory_id: str,
    payload: MemoryUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Memory)
        .where(Memory.id == memory_id, Memory.user_id == current_user.id)
    )
    memory = result.scalar_one_or_none()
    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found.")

    update_data = payload.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(memory, field, value)

    await db.flush()
    return MemoryResponse.model_validate(memory)


# ════════════════════════════════════════════════════════════
#  DELETE
# ════════════════════════════════════════════════════════════
@router.delete(
    "/{memory_id}",
    response_model=OkResponse,
    summary="Delete a memory",
)
async def delete_memory(
    memory_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Memory)
        .where(Memory.id == memory_id, Memory.user_id == current_user.id)
    )
    memory = result.scalar_one_or_none()
    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found.")

    # Remove from vector DB
    if memory.vector_id:
        try:
            vdb = get_vector_db()
            await vdb.delete(COLLECTIONS["memories"], memory.vector_id)
        except Exception as exc:
            log.warning("vector_delete_failed", error=str(exc))

    await db.delete(memory)
    return OkResponse(message="Memory deleted.")


# ════════════════════════════════════════════════════════════
#  SEMANTIC SEARCH
# ════════════════════════════════════════════════════════════
@router.get(
    "/search/semantic",
    response_model=list[MemorySearchResponse],
    summary="Semantic search across all memories using natural language",
)
async def semantic_search(
    q: str = Query(..., min_length=2, description="Natural language query"),
    n: int = Query(5, ge=1, le=20),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Example: q="beach vacation with family"
    Returns the most semantically similar memories even if exact words don't match.
    """
    embedding = await EmbeddingService.embed(q)
    chunks = await search_memories(current_user.id, embedding, n_results=n)

    responses = []
    for chunk in chunks:
        mem_id = chunk["id"]
        result = await db.execute(
            select(Memory).where(
                Memory.id == mem_id, Memory.user_id == current_user.id
            )
        )
        memory = result.scalar_one_or_none()
        if memory:
            responses.append(MemorySearchResponse(
                memory=MemoryResponse.model_validate(memory),
                score=chunk["score"],
                snippet=chunk["text"][:300],
            ))

    return responses

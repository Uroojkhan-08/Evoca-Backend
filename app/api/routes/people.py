"""
EVOCA — People (Relationships) Routes

POST   /people                      — Add a person
GET    /people                      — List all people
GET    /people/{id}                 — Get a specific person
PATCH  /people/{id}                 — Update person info
DELETE /people/{id}                 — Remove person
POST   /people/{id}/photo           — Upload face photo → triggers face registration
POST   /people/{id}/interactions    — Log an interaction
POST   /people/identify             — Identify a person from a photo
"""
import uuid
from typing import Optional
from fastapi import (
    APIRouter, Depends, HTTPException, status,
    UploadFile, File, Query,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, desc
import structlog

from app.core.database import get_db
from app.core.security import get_current_user
from app.models.user import User, Person
from app.schemas.schemas import (
    PersonCreateRequest, PersonResponse, PersonUpdateRequest,
    AddInteractionRequest, FaceRecognitionResult, OkResponse,
)
from app.services.storage_service import StorageService
from app.services.ai_pipeline import EmbeddingService, FaceRecognitionService
from app.services.vector_db import store_person_vector

log = structlog.get_logger(__name__)
router = APIRouter(prefix="/people", tags=["People"])


# ════════════════════════════════════════════════════════════
#  CREATE
# ════════════════════════════════════════════════════════════
@router.post(
    "",
    response_model=PersonResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Add an important person to the patient's network",
)
async def create_person(
    payload: PersonCreateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    person_id = str(uuid.uuid4())

    person = Person(
        id=person_id,
        user_id=current_user.id,
        full_name=payload.full_name,
        relationship_type=payload.relationship_type,
        nickname=payload.nickname,
        bio=payload.bio,
        phone=payload.phone,
        email=payload.email,
        interactions=[i.model_dump() for i in (payload.interactions or [])],
    )
    db.add(person)
    await db.flush()

    # Build person semantic embedding for chatbot RAG
    await _embed_and_store_person(person, current_user.id)

    log.info("person_created", person_id=person_id, name=payload.full_name)
    return PersonResponse.model_validate(person)


# ════════════════════════════════════════════════════════════
#  LIST
# ════════════════════════════════════════════════════════════
@router.get(
    "",
    response_model=list[PersonResponse],
    summary="List all people in the patient's network",
)
async def list_people(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Person)
        .where(Person.user_id == current_user.id)
        .order_by(Person.full_name)
    )
    people = result.scalars().all()
    return [PersonResponse.model_validate(p) for p in people]


# ════════════════════════════════════════════════════════════
#  GET ONE
# ════════════════════════════════════════════════════════════
@router.get(
    "/{person_id}",
    response_model=PersonResponse,
    summary="Get a specific person by ID",
)
async def get_person(
    person_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    person = await _get_person_or_404(person_id, current_user.id, db)
    return PersonResponse.model_validate(person)


# ════════════════════════════════════════════════════════════
#  UPDATE
# ════════════════════════════════════════════════════════════
@router.patch(
    "/{person_id}",
    response_model=PersonResponse,
    summary="Update person metadata",
)
async def update_person(
    person_id: str,
    payload: PersonUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    person = await _get_person_or_404(person_id, current_user.id, db)

    for field, value in payload.model_dump(exclude_unset=True).items():
        setattr(person, field, value)

    # Re-embed with updated info
    await _embed_and_store_person(person, current_user.id)
    await db.flush()

    return PersonResponse.model_validate(person)


# ════════════════════════════════════════════════════════════
#  DELETE
# ════════════════════════════════════════════════════════════
@router.delete(
    "/{person_id}",
    response_model=OkResponse,
    summary="Remove a person from the network",
)
async def delete_person(
    person_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    person = await _get_person_or_404(person_id, current_user.id, db)

    # Remove from vector DB
    if person.face_vector_id:
        try:
            from app.services.vector_db import get_vector_db, COLLECTIONS
            vdb = get_vector_db()
            await vdb.delete(COLLECTIONS["people"], person.face_vector_id)
        except Exception as exc:
            log.warning("person_vector_delete_failed", error=str(exc))

    await db.delete(person)
    return OkResponse(message=f"{person.full_name} removed from your network.")


# ════════════════════════════════════════════════════════════
#  UPLOAD FACE PHOTO
# ════════════════════════════════════════════════════════════
@router.post(
    "/{person_id}/photo",
    response_model=PersonResponse,
    summary="Upload a face photo for a person — triggers face recognition registration",
)
async def upload_person_photo(
    person_id: str,
    photo: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    After uploading, this person's face will be recognized
    in future memory photos automatically.
    """
    person = await _get_person_or_404(person_id, current_user.id, db)

    photo_url, _ = await StorageService.upload(
        photo, media_type="face",
        user_id=current_user.id, entity_id=person_id
    )
    person.photo_url = photo_url

    # Dispatch face registration task
    try:
        from app.workers.tasks import register_person_face_task
        register_person_face_task.delay(person_id, current_user.id, photo_url)
    except Exception as exc:
        log.warning("celery_unavailable_face_reg_skipped", error=str(exc))
        person.face_registered = False

    await db.flush()
    log.info("person_photo_uploaded", person_id=person_id)
    return PersonResponse.model_validate(person)


# ════════════════════════════════════════════════════════════
#  LOG INTERACTION
# ════════════════════════════════════════════════════════════
@router.post(
    "/{person_id}/interactions",
    response_model=PersonResponse,
    summary="Log a new interaction / conversation with this person",
)
async def add_interaction(
    person_id: str,
    payload: AddInteractionRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    person = await _get_person_or_404(person_id, current_user.id, db)

    interactions = list(person.interactions or [])
    interactions.insert(0, payload.model_dump())   # newest first
    person.interactions = interactions

    # Re-embed to include new interaction context
    await _embed_and_store_person(person, current_user.id)
    await db.flush()

    log.info("interaction_added", person_id=person_id, topic=payload.topic)
    return PersonResponse.model_validate(person)


# ════════════════════════════════════════════════════════════
#  IDENTIFY FACE IN PHOTO
# ════════════════════════════════════════════════════════════
@router.post(
    "/identify",
    response_model=list[FaceRecognitionResult],
    summary="Upload a photo to identify who is in it",
)
async def identify_person(
    photo: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Useful for the patient to take a photo of someone and
    ask EVOCA "who is this?"
    """
    import tempfile, os
    contents = await photo.read()
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    # Load all registered people
    result = await db.execute(
        select(Person).where(
            Person.user_id == current_user.id,
            Person.face_registered == True,
        )
    )
    people = result.scalars().all()

    known_people = []
    for p in people:
        if p.photo_url:
            face_path = StorageService.local_path_from_url(p.photo_url) or p.photo_url
            known_people.append({
                "person_id": p.id,
                "name": p.full_name,
                "face_photo_path": face_path,
            })

    try:
        matches = await FaceRecognitionService.detect_and_recognize(
            tmp_path, known_people
        )
    finally:
        os.unlink(tmp_path)

    return matches


# ── Helpers ───────────────────────────────────────────────────

async def _get_person_or_404(
    person_id: str, user_id: str, db: AsyncSession
) -> Person:
    result = await db.execute(
        select(Person).where(Person.id == person_id, Person.user_id == user_id)
    )
    person = result.scalar_one_or_none()
    if not person:
        raise HTTPException(status_code=404, detail="Person not found.")
    return person


async def _embed_and_store_person(person: Person, user_id: str):
    """Build a semantic text representation and store in vector DB."""
    interactions_text = ""
    if person.interactions:
        recent = person.interactions[:5]
        interactions_text = " | ".join(
            f"{i.get('date','')}: {i.get('topic','')}: {i.get('notes','')}"
            for i in recent
        )
    person_text = (
        f"{person.full_name} is {person.relationship_type}. "
        f"{person.bio or ''} "
        f"Phone: {person.phone or 'N/A'}. "
        f"Interactions: {interactions_text}"
    ).strip()

    embedding = await EmbeddingService.embed(person_text)
    vector_id = await store_person_vector(
        person_id=person.id,
        user_id=user_id,
        person_text=person_text,
        embedding=embedding,
    )
    person.face_vector_id = vector_id

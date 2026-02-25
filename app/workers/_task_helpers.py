"""
EVOCA — Celery Task Helpers

Async business logic called from Celery tasks.
Celery tasks are sync → they call asyncio.run() → these async functions.
"""
import os
from typing import Optional
import structlog

from app.core.database import AsyncSessionLocal
from app.models.user import Memory, Person, PersonFace, User, MemoryResearch
from app.services.ai_pipeline import (
    MemoryPipeline, FaceRecognitionService, EmbeddingService
)
from app.services.vector_db import store_person_vector
from app.services.storage_service import StorageService
from sqlalchemy import select, desc, func
from datetime import datetime, timezone, timedelta

log = structlog.get_logger(__name__)


async def run_memory_pipeline(memory_id: str, user_id: str):
    """
    Full AI pipeline for a memory:
      1. Load Memory record from DB
      2. Resolve file paths (URL → local path)
      3. Load known people for face recognition
      4. Run MemoryPipeline.process()
      5. Update Memory record with results
    """
    async with AsyncSessionLocal() as db:
        # Load memory
        result = await db.execute(select(Memory).where(Memory.id == memory_id))
        memory = result.scalar_one_or_none()
        if not memory:
            log.error("pipeline_memory_not_found", memory_id=memory_id)
            return

        # Mark as processing
        memory.processing_status = "processing"
        await db.flush()

        # Resolve paths
        image_path: Optional[str] = None
        audio_path: Optional[str] = None

        if memory.photo_url:
            image_path = StorageService.local_path_from_url(memory.photo_url) \
                         or memory.photo_url

        if memory.audio_url:
            audio_path = StorageService.local_path_from_url(memory.audio_url) \
                         or memory.audio_url

        # Load all known people with face photos
        people_result = await db.execute(
            select(Person)
            .where(Person.user_id == user_id)
            .where(Person.face_registered == True)
        )
        all_people = people_result.scalars().all()

        # Build known_people list for face recognition
        known_people = []
        for person in all_people:
            if person.photo_url:
                face_path = StorageService.local_path_from_url(person.photo_url) \
                            or person.photo_url
                known_people.append({
                    "person_id": person.id,
                    "name": person.full_name,
                    "face_photo_path": face_path,
                })

        # Run the full AI pipeline
        pipeline_result = await MemoryPipeline.process(
            memory_id=memory_id,
            user_id=user_id,
            image_path=image_path,
            audio_path=audio_path,
            description=memory.description,
            known_people=known_people,
        )

        # Update memory record
        if pipeline_result.success:
            memory.photo_summary = pipeline_result.photo_summary
            memory.voice_transcript = pipeline_result.voice_transcript
            memory.combined_text = pipeline_result.combined_text
            memory.vector_id = pipeline_result.vector_id
            memory.detected_person_ids = [
                f.person_id for f in (pipeline_result.detected_faces or [])
                if f.matched and f.person_id
            ]
            memory.processing_status = "complete"
            log.info("pipeline_memory_updated", memory_id=memory_id)
        else:
            memory.processing_status = "failed"
            memory.processing_error = pipeline_result.error
            log.error("pipeline_memory_failed", memory_id=memory_id,
                      error=pipeline_result.error)

        await db.commit()


async def run_face_registration(person_id: str, user_id: str, face_photo_url: str):
    """
    Register a person's face in the vector DB.
    Called when a new Person is added with a photo.

    Steps:
      1. Extract face embedding from photo (DeepFace / Facenet512)
      2. Store embedding in IrisDB (people collection)
      3. Also build person_text and store semantic embedding
      4. Mark Person.face_registered = True
    """
    async with AsyncSessionLocal() as db:
        result = await db.execute(select(Person).where(Person.id == person_id))
        person = result.scalar_one_or_none()
        if not person:
            log.error("face_reg_person_not_found", person_id=person_id)
            return

        image_path = StorageService.local_path_from_url(face_photo_url) \
                     or face_photo_url

        # ── Step 1: Extract face embedding ────────────────────
        face_embedding = await FaceRecognitionService.extract_face_embedding(image_path)
        if face_embedding:
            # Save face sample record
            face_sample = PersonFace(
                person_id=person_id,
                photo_url=face_photo_url,
                embedding=face_embedding,
            )
            db.add(face_sample)

        # ── Step 2 & 3: Semantic embedding for chatbot RAG ────
        # Build rich text description of the person
        interactions_text = ""
        if person.interactions:
            recent = person.interactions[:5]  # last 5 interactions
            interactions_text = " ".join(
                f"On {i.get('date','')}, topic: {i.get('topic','')}: {i.get('notes','')}"
                for i in recent
            )

        person_text = (
            f"{person.full_name} is {person.relationship_type}. "
            f"{person.bio or ''} "
            f"Contact: {person.phone or ''} {person.email or ''}. "
            f"Recent interactions: {interactions_text}"
        ).strip()

        semantic_embedding = await EmbeddingService.embed(person_text)
        vector_id = await store_person_vector(
            person_id=person_id,
            user_id=user_id,
            person_text=person_text,
            embedding=semantic_embedding,
        )
        person.face_vector_id = vector_id
        person.face_registered = True

        log.info("face_registration_complete", person_id=person_id,
                 has_face_embed=bool(face_embedding))
        await db.commit()


async def run_research_analysis(user_id: str):
    """
    Longitudinal Memory Degradation Analysis.
    Runs daily via Celery Beat.

    Analyzes:
      - Number of memories added
      - Repeated chat questions (proxy for disorientation)
      - Chat frequency and complexity
      - Recall vs. recognition patterns
    Creates a MemoryResearch record for clinical tracking.
    """
    async with AsyncSessionLocal() as db:
        from app.models.user import ChatMessage
        since = datetime.now(timezone.utc) - timedelta(days=7)

        # Count memories added this week
        mem_count = await db.scalar(
            select(func.count()).where(
                Memory.user_id == user_id,
                Memory.created_at >= since,
            )
        )

        # Count chat messages (user only) this week
        chat_count = await db.scalar(
            select(func.count()).where(
                ChatMessage.user_id == user_id,
                ChatMessage.role == "user",
                ChatMessage.created_at >= since,
            )
        )

        # Simple repeated question detection:
        # fetch user messages and look for duplicates
        msgs_result = await db.execute(
            select(ChatMessage.content)
            .where(
                ChatMessage.user_id == user_id,
                ChatMessage.role == "user",
                ChatMessage.created_at >= since,
            )
        )
        messages = [m[0].lower().strip() for m in msgs_result.all()]
        # Count messages that appeared more than once
        from collections import Counter
        counts = Counter(messages)
        repeated_count = sum(1 for c in counts.values() if c > 1)

        # Basic recall score heuristic (placeholder for clinical scoring)
        # In production: use structured cognitive assessment via chatbot
        recall_score = max(0.0, 100.0 - (repeated_count * 5))

        research = MemoryResearch(
            user_id=user_id,
            recall_score=recall_score,
            total_chats=chat_count or 0,
            repeated_questions=repeated_count,
            memories_added=mem_count or 0,
            raw_metrics={
                "period_days": 7,
                "message_count": chat_count,
                "unique_questions": len(set(messages)),
                "repeated_questions": repeated_count,
            },
        )
        db.add(research)
        await db.commit()
        log.info("research_analysis_complete", user_id=user_id,
                 recall_score=recall_score, repeated=repeated_count)

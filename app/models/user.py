"""
EVOCA — SQLAlchemy ORM Models

Tables:
  users           — patient accounts
  memories        — text/photo/voice memories (Memory DB)
  people          — relationships & face embeddings (People DB)
  person_faces    — face encoding vectors per person
  chat_messages   — chatbot conversation history
  memory_research — longitudinal degradation tracking data
"""
import uuid
from datetime import datetime, timezone
from typing import List, Optional
from sqlalchemy import (
    String, Text, Float, Boolean, Integer,
    ForeignKey, DateTime, Enum, JSON, LargeBinary,
)
from sqlalchemy.dialects.postgresql import UUID, ARRAY
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid.uuid4())


# ════════════════════════════════════════════════════════════
#  USER
# ════════════════════════════════════════════════════════════
class User(Base):
    """
    Represents an Alzheimer's patient using EVOCA.
    One user owns all their memories, people, and chat history.
    """
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=_uuid
    )
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)

    # Profile fields (shown on Profile page)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    date_of_birth: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    phone: Mapped[Optional[str]] = mapped_column(String(50))
    city: Mapped[Optional[str]] = mapped_column(String(100))
    bio: Mapped[Optional[str]] = mapped_column(Text)
    profile_photo_url: Mapped[Optional[str]] = mapped_column(Text)

    # Medical profile
    medical_conditions: Mapped[Optional[list]] = mapped_column(JSON, default=list)
    # e.g. [{"name": "Alzheimer's", "severity": "moderate", "notes": "..."}]

    medications: Mapped[Optional[list]] = mapped_column(JSON, default=list)
    # e.g. [{"name": "Donepezil", "dose": "10mg", "frequency": "once daily"}]

    emergency_contact_name: Mapped[Optional[str]] = mapped_column(String(255))
    emergency_contact_phone: Mapped[Optional[str]] = mapped_column(String(50))
    caregiver_email: Mapped[Optional[str]] = mapped_column(String(255))

    # Account state
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    is_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now
    )

    # Relationships
    memories: Mapped[List["Memory"]] = relationship(
        "Memory", back_populates="user", cascade="all, delete-orphan"
    )
    people: Mapped[List["Person"]] = relationship(
        "Person", back_populates="user", cascade="all, delete-orphan"
    )
    chat_messages: Mapped[List["ChatMessage"]] = relationship(
        "ChatMessage", back_populates="user", cascade="all, delete-orphan"
    )
    research_entries: Mapped[List["MemoryResearch"]] = relationship(
        "MemoryResearch", back_populates="user", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<User id={self.id} name={self.full_name}>"


# ════════════════════════════════════════════════════════════
#  MEMORY  (Memory DB)
# ════════════════════════════════════════════════════════════
class Memory(Base):
    """
    A single memory stored by a patient.

    Pipeline flow that creates a Memory:
      1. User uploads photo + optional voice note
      2. Face Detection (OpenCV/CNN) → identifies people in photo
      3. Image-to-Text (Qwen) → generates photo_summary
      4. Speech-to-Text (Whisper) → transcribes voice_transcript
      5. Combined text embedded → stored in IrisDB vector store
      6. This record is created in PostgreSQL with all metadata
    """
    __tablename__ = "memories"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )

    # User-provided
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)  # hand-typed note
    memory_date: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))

    # File references
    photo_url: Mapped[Optional[str]] = mapped_column(Text)       # S3 / local path
    audio_url: Mapped[Optional[str]] = mapped_column(Text)       # S3 / local path

    # AI-generated content
    photo_summary: Mapped[Optional[str]] = mapped_column(Text)   # Qwen output
    voice_transcript: Mapped[Optional[str]] = mapped_column(Text) # Whisper output
    combined_text: Mapped[Optional[str]] = mapped_column(Text)   # used for embedding

    # Face recognition results (list of person IDs detected in this photo)
    detected_person_ids: Mapped[Optional[list]] = mapped_column(JSON, default=list)

    # Vector DB reference
    vector_id: Mapped[Optional[str]] = mapped_column(String(36))  # IrisDB doc id

    # Processing status
    processing_status: Mapped[str] = mapped_column(
        String(50), default="pending"
        # pending | processing | complete | failed
    )
    processing_error: Mapped[Optional[str]] = mapped_column(Text)

    # Metadata
    location: Mapped[Optional[str]] = mapped_column(String(255))
    tags: Mapped[Optional[list]] = mapped_column(JSON, default=list)
    is_featured: Mapped[bool] = mapped_column(Boolean, default=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="memories")

    def __repr__(self) -> str:
        return f"<Memory id={self.id} title={self.title} user={self.user_id}>"


# ════════════════════════════════════════════════════════════
#  PERSON  (People DB)
# ════════════════════════════════════════════════════════════
class Person(Base):
    """
    Represents an important person in the patient's life.
    Stores face embeddings for recognition in new photos.

    Pipeline:
      When user registers a person with their photo:
        1. Face Detection → extract face region
        2. CNN → compute face embedding vector
        3. Embedding stored in IrisDB (for fast similarity search)
        4. This record holds metadata
    """
    __tablename__ = "people"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )

    # Identity
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    relationship_type: Mapped[str] = mapped_column(String(100), nullable=False)
    # e.g. "spouse", "son", "daughter", "close friend", "caregiver", "doctor"

    nickname: Mapped[Optional[str]] = mapped_column(String(100))
    bio: Mapped[Optional[str]] = mapped_column(Text)
    photo_url: Mapped[Optional[str]] = mapped_column(Text)

    # Contact
    phone: Mapped[Optional[str]] = mapped_column(String(50))
    email: Mapped[Optional[str]] = mapped_column(String(255))

    # Interaction log (rich history for chatbot context)
    interactions: Mapped[Optional[list]] = mapped_column(JSON, default=list)
    # e.g. [{"date": "2024-09-12", "topic": "Vacation Plans", "notes": "..."}]

    # Vector DB reference for face embeddings
    face_vector_id: Mapped[Optional[str]] = mapped_column(String(36))

    # Processing state
    face_registered: Mapped[bool] = mapped_column(Boolean, default=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="people")
    face_samples: Mapped[List["PersonFace"]] = relationship(
        "PersonFace", back_populates="person", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Person id={self.id} name={self.full_name}>"


class PersonFace(Base):
    """
    Stores multiple face sample photos per person.
    More samples = better recognition accuracy.
    """
    __tablename__ = "person_faces"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    person_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("people.id", ondelete="CASCADE"), nullable=False, index=True
    )
    photo_url: Mapped[str] = mapped_column(Text, nullable=False)
    # The 128-d or 512-d face embedding stored as JSON array
    embedding: Mapped[Optional[list]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    person: Mapped["Person"] = relationship("Person", back_populates="face_samples")


# ════════════════════════════════════════════════════════════
#  CHAT MESSAGE  (ChatBot history)
# ════════════════════════════════════════════════════════════
class ChatMessage(Base):
    """
    Full conversation history between patient and EVOCA chatbot.
    Used both for display and as GPT-4o context window.
    """
    __tablename__ = "chat_messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )

    role: Mapped[str] = mapped_column(String(20), nullable=False)
    # "user" | "assistant" | "system"

    content: Mapped[str] = mapped_column(Text, nullable=False)

    # For voice messages: the original audio
    audio_url: Mapped[Optional[str]] = mapped_column(Text)

    # Retrieved context chunks used to generate this response
    context_chunks: Mapped[Optional[list]] = mapped_column(JSON)
    # e.g. [{"source": "memory", "id": "...", "text": "..."}]

    # Tokens used (for monitoring)
    prompt_tokens: Mapped[Optional[int]] = mapped_column(Integer)
    completion_tokens: Mapped[Optional[int]] = mapped_column(Integer)

    session_id: Mapped[Optional[str]] = mapped_column(String(36))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    user: Mapped["User"] = relationship("User", back_populates="chat_messages")


# ════════════════════════════════════════════════════════════
#  MEMORY RESEARCH (Longitudinal Degradation Analysis)
# ════════════════════════════════════════════════════════════
class MemoryResearch(Base):
    """
    Periodic cognitive assessments for longitudinal tracking.
    Feeds the Research Module shown in the second architectural diagram.
    Tracks memory degradation over time — surfaced to caregivers/doctors.
    """
    __tablename__ = "memory_research"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )

    assessment_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    # Cognitive metrics (scored by AI analysis of chat patterns)
    recall_score: Mapped[Optional[float]] = mapped_column(Float)       # 0–100
    recognition_score: Mapped[Optional[float]] = mapped_column(Float)  # 0–100
    language_fluency_score: Mapped[Optional[float]] = mapped_column(Float)
    disorientation_events: Mapped[Optional[int]] = mapped_column(Integer, default=0)

    # Chat interaction stats for this period
    total_chats: Mapped[Optional[int]] = mapped_column(Integer, default=0)
    repeated_questions: Mapped[Optional[int]] = mapped_column(Integer, default=0)
    # High repeated_questions → possible degradation signal

    # Memories added/recalled in this period
    memories_added: Mapped[Optional[int]] = mapped_column(Integer, default=0)
    memories_recalled: Mapped[Optional[int]] = mapped_column(Integer, default=0)

    # Raw data for further analysis
    raw_metrics: Mapped[Optional[dict]] = mapped_column(JSON)
    clinical_notes: Mapped[Optional[str]] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    user: Mapped["User"] = relationship("User", back_populates="research_entries")

"""
EVOCA — Pydantic Schemas (Request / Response validation)
"""
from datetime import datetime
from typing import Optional, List, Any
from pydantic import BaseModel, EmailStr, Field, ConfigDict


# ════════════════════════════════════════════════════════════
#  SHARED
# ════════════════════════════════════════════════════════════
class OkResponse(BaseModel):
    ok: bool = True
    message: str = "Success"


# ════════════════════════════════════════════════════════════
#  AUTH
# ════════════════════════════════════════════════════════════
class RegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=255)
    email: EmailStr
    password: str = Field(..., min_length=8)
    phone: Optional[str] = None
    city: Optional[str] = None
    date_of_birth: Optional[datetime] = None


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str
    full_name: str


# ════════════════════════════════════════════════════════════
#  USER / PROFILE
# ════════════════════════════════════════════════════════════
class MedicalCondition(BaseModel):
    name: str
    severity: Optional[str] = None          # mild | moderate | severe
    notes: Optional[str] = None
    diagnosed_on: Optional[str] = None


class Medication(BaseModel):
    name: str
    dose: Optional[str] = None
    frequency: Optional[str] = None
    prescribed_by: Optional[str] = None


class UserProfileResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    email: str
    full_name: str
    date_of_birth: Optional[datetime]
    phone: Optional[str]
    city: Optional[str]
    bio: Optional[str]
    profile_photo_url: Optional[str]
    medical_conditions: Optional[List[MedicalCondition]] = []
    medications: Optional[List[Medication]] = []
    emergency_contact_name: Optional[str]
    emergency_contact_phone: Optional[str]
    caregiver_email: Optional[str]
    is_active: bool
    created_at: datetime


class UserProfileUpdateRequest(BaseModel):
    full_name: Optional[str] = None
    phone: Optional[str] = None
    city: Optional[str] = None
    bio: Optional[str] = None
    date_of_birth: Optional[datetime] = None
    medical_conditions: Optional[List[MedicalCondition]] = None
    medications: Optional[List[Medication]] = None
    emergency_contact_name: Optional[str] = None
    emergency_contact_phone: Optional[str] = None
    caregiver_email: Optional[str] = None


# ════════════════════════════════════════════════════════════
#  MEMORY
# ════════════════════════════════════════════════════════════
class MemoryCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None
    memory_date: Optional[datetime] = None
    location: Optional[str] = None
    tags: Optional[List[str]] = []


class MemoryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    user_id: str
    title: str
    description: Optional[str]
    memory_date: Optional[datetime]
    photo_url: Optional[str]
    audio_url: Optional[str]
    photo_summary: Optional[str]      # Qwen output
    voice_transcript: Optional[str]   # Whisper output
    combined_text: Optional[str]
    detected_person_ids: Optional[List[str]] = []
    processing_status: str
    location: Optional[str]
    tags: Optional[List[str]] = []
    is_featured: bool
    created_at: datetime


class MemoryListResponse(BaseModel):
    items: List[MemoryResponse]
    total: int
    page: int
    page_size: int


class MemoryUpdateRequest(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    memory_date: Optional[datetime] = None
    location: Optional[str] = None
    tags: Optional[List[str]] = None
    is_featured: Optional[bool] = None


class MemorySearchResponse(BaseModel):
    memory: MemoryResponse
    score: float              # semantic similarity score
    snippet: Optional[str]    # relevant excerpt


# ════════════════════════════════════════════════════════════
#  PERSON (People DB)
# ════════════════════════════════════════════════════════════
class InteractionEntry(BaseModel):
    date: str
    topic: str
    notes: Optional[str] = None


class PersonCreateRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=255)
    relationship_type: str = Field(..., min_length=2)
    nickname: Optional[str] = None
    bio: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[EmailStr] = None
    interactions: Optional[List[InteractionEntry]] = []


class PersonResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    user_id: str
    full_name: str
    relationship_type: str
    nickname: Optional[str]
    bio: Optional[str]
    photo_url: Optional[str]
    phone: Optional[str]
    email: Optional[str]
    interactions: Optional[List[Any]] = []
    face_registered: bool
    created_at: datetime


class PersonUpdateRequest(BaseModel):
    full_name: Optional[str] = None
    relationship_type: Optional[str] = None
    nickname: Optional[str] = None
    bio: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[EmailStr] = None


class AddInteractionRequest(BaseModel):
    date: str
    topic: str
    notes: Optional[str] = None


class FaceRecognitionResult(BaseModel):
    person_id: Optional[str]
    full_name: Optional[str]
    confidence: float
    matched: bool


# ════════════════════════════════════════════════════════════
#  CHAT
# ════════════════════════════════════════════════════════════
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str] = None


class ContextChunk(BaseModel):
    source: str             # "memory" | "person" | "profile"
    id: Optional[str]
    text: str
    score: float


class ChatResponse(BaseModel):
    message_id: str
    role: str = "assistant"
    content: str
    context_chunks: Optional[List[ContextChunk]] = []
    session_id: str
    created_at: datetime


class ChatMessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    role: str
    content: str
    audio_url: Optional[str]
    context_chunks: Optional[List[Any]]
    created_at: datetime


class ChatHistoryResponse(BaseModel):
    messages: List[ChatMessageResponse]
    total: int


# ════════════════════════════════════════════════════════════
#  AI PROCESSING — internal use
# ════════════════════════════════════════════════════════════
class ProcessingResult(BaseModel):
    success: bool
    photo_summary: Optional[str] = None
    voice_transcript: Optional[str] = None
    combined_text: Optional[str] = None
    detected_faces: Optional[List[FaceRecognitionResult]] = []
    vector_id: Optional[str] = None
    error: Optional[str] = None


# ════════════════════════════════════════════════════════════
#  RESEARCH
# ════════════════════════════════════════════════════════════
class ResearchEntryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    assessment_date: datetime
    recall_score: Optional[float]
    recognition_score: Optional[float]
    language_fluency_score: Optional[float]
    disorientation_events: Optional[int]
    total_chats: Optional[int]
    repeated_questions: Optional[int]
    memories_added: Optional[int]
    memories_recalled: Optional[int]
    clinical_notes: Optional[str]
    created_at: datetime

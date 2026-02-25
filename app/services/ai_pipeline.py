"""
EVOCA — AI Pipeline Service

Implements the exact flow from Fig 5.1:

  User (photo + voice)
    │
    ├─► Face Detection & Recognition (OpenCV + CNN / DeepFace)
    │     → returns matched Person names + confidence scores
    │
    ├─► Image-to-Text (Qwen VL)
    │     → generates natural-language photo summary
    │
    └─► Speech-to-Text (Whisper)
          → transcribes voice recording

All three outputs flow into:
  combined_text = photo_summary + transcript + description
    → OpenAI embedding → IrisDB vector store
    → PostgreSQL (stored on Memory record)
"""
import os
import io
import uuid
import asyncio
import tempfile
from typing import Optional, List, Tuple, Dict, Any
from pathlib import Path
import structlog

from app.core.config import settings
from app.schemas.schemas import FaceRecognitionResult, ProcessingResult

log = structlog.get_logger(__name__)


# ════════════════════════════════════════════════════════════
#  EMBEDDING SERVICE (OpenAI text-embedding-3-large)
# ════════════════════════════════════════════════════════════
class EmbeddingService:
    """
    Converts text → 1536-dimensional vector using OpenAI embeddings.
    Used for both storing and querying the vector DB.
    """
    _client = None

    @classmethod
    def _get_client(cls):
        if cls._client is None:
            from openai import AsyncOpenAI
            cls._client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        return cls._client

    @classmethod
    async def embed(cls, text: str) -> List[float]:
        """
        Embed a single text string.
        Returns a 1536-d float vector.
        """
        if not text or not text.strip():
            # Return zero vector for empty text
            return [0.0] * settings.OPENAI_EMBEDDING_DIMENSIONS

        client = cls._get_client()
        response = await client.embeddings.create(
            input=text[:8000],  # token limit safety
            model=settings.OPENAI_EMBEDDING_MODEL,
            dimensions=settings.OPENAI_EMBEDDING_DIMENSIONS,
        )
        return response.data[0].embedding

    @classmethod
    async def embed_batch(cls, texts: List[str]) -> List[List[float]]:
        """Embed multiple texts in one API call (more efficient)."""
        if not texts:
            return []
        client = cls._get_client()
        response = await client.embeddings.create(
            input=[t[:8000] for t in texts],
            model=settings.OPENAI_EMBEDDING_MODEL,
            dimensions=settings.OPENAI_EMBEDDING_DIMENSIONS,
        )
        return [item.embedding for item in response.data]


# ════════════════════════════════════════════════════════════
#  WHISPER — Speech-to-Text
# ════════════════════════════════════════════════════════════
class WhisperService:
    """
    Transcribes audio files using OpenAI Whisper.
    Supports: mp3, mp4, wav, webm, ogg, flac, m4a

    Two modes:
      - LOCAL: loads Whisper model directly (offline, free)
      - API:   calls OpenAI Whisper API (easier, requires key)
    """
    _model = None

    @classmethod
    def _get_local_model(cls):
        """Load Whisper model into memory (cached after first call)."""
        if cls._model is None:
            import whisper
            log.info("whisper_loading_model", size=settings.WHISPER_MODEL_SIZE)
            cls._model = whisper.load_model(
                settings.WHISPER_MODEL_SIZE,
                device=settings.WHISPER_DEVICE,
            )
            log.info("whisper_model_ready")
        return cls._model

    @classmethod
    async def transcribe_file(cls, audio_path: str) -> str:
        """
        Transcribe an audio file to text.
        Returns the transcript string (empty string on failure).
        """
        try:
            # Run in executor to avoid blocking the async event loop
            loop = asyncio.get_event_loop()
            transcript = await loop.run_in_executor(
                None, cls._transcribe_sync, audio_path
            )
            log.info("whisper_transcribed", path=audio_path, length=len(transcript))
            return transcript
        except Exception as exc:
            log.error("whisper_transcribe_failed", error=str(exc))
            return ""

    @classmethod
    def _transcribe_sync(cls, audio_path: str) -> str:
        """Synchronous transcription (runs in thread pool)."""
        model = cls._get_local_model()
        result = model.transcribe(audio_path, fp16=False)
        return result.get("text", "").strip()

    @classmethod
    async def transcribe_bytes(cls, audio_bytes: bytes, suffix: str = ".wav") -> str:
        """Transcribe audio from raw bytes (e.g., from API upload)."""
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        try:
            return await cls.transcribe_file(tmp_path)
        finally:
            os.unlink(tmp_path)


# ════════════════════════════════════════════════════════════
#  QWEN — Image-to-Text (Vision Language Model)
# ════════════════════════════════════════════════════════════
class QwenService:
    """
    Generates natural-language summaries from photos using Qwen-VL.

    The summary describes:
      - Scene and setting
      - People visible (names if faces are recognized)
      - Activities and emotions
      - Objects and context

    This summary becomes part of the memory's combined_text,
    which is then embedded and stored in IrisDB.
    """
    _model = None
    _tokenizer = None

    @classmethod
    def _load_model(cls):
        if cls._model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch
            log.info("qwen_loading_model", model=settings.QWEN_MODEL)
            cls._tokenizer = AutoTokenizer.from_pretrained(
                settings.QWEN_MODEL,
                trust_remote_code=True,
            )
            cls._model = AutoModelForCausalLM.from_pretrained(
                settings.QWEN_MODEL,
                device_map=settings.QWEN_DEVICE,
                trust_remote_code=True,
            ).eval()
            log.info("qwen_model_ready")
        return cls._model, cls._tokenizer

    @classmethod
    async def describe_image(
        cls,
        image_path: str,
        known_faces: Optional[List[str]] = None,
    ) -> str:
        """
        Generate a detailed text description of an image.

        Args:
            image_path: Path to the image file
            known_faces: Names of people detected by face recognition

        Returns:
            A descriptive paragraph about the image
        """
        try:
            loop = asyncio.get_event_loop()
            summary = await loop.run_in_executor(
                None, cls._describe_sync, image_path, known_faces
            )
            log.info("qwen_described", path=image_path, length=len(summary))
            return summary
        except Exception as exc:
            log.error("qwen_describe_failed", error=str(exc))
            # Fallback: basic description
            return "A personal photo memory."

    @classmethod
    def _describe_sync(
        cls,
        image_path: str,
        known_faces: Optional[List[str]] = None,
    ) -> str:
        model, tokenizer = cls._load_model()

        face_hint = ""
        if known_faces:
            face_hint = f"The following people are in this photo: {', '.join(known_faces)}. "

        query = tokenizer.from_list_format([
            {"image": image_path},
            {"text": (
                f"{face_hint}Please describe this photo in detail for an Alzheimer's "
                "patient's memory log. Include: what is happening, who is present, "
                "the setting/location, the mood or emotion, and any notable objects. "
                "Write 2-3 sentences in a warm, personal tone."
            )},
        ])
        response, _ = model.chat(tokenizer, query=query, history=None)
        return response.strip()

    @classmethod
    async def describe_image_bytes(cls, image_bytes: bytes, suffix: str = ".jpg") -> str:
        """Describe image from raw bytes."""
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(image_bytes)
            tmp_path = tmp.name
        try:
            return await cls.describe_image(tmp_path)
        finally:
            os.unlink(tmp_path)


# ════════════════════════════════════════════════════════════
#  FACE DETECTION & RECOGNITION (OpenCV + DeepFace / CNN)
# ════════════════════════════════════════════════════════════
class FaceRecognitionService:
    """
    Two-stage pipeline:
      Stage 1 — Detection: Find faces in the photo (OpenCV Haar / DNN)
      Stage 2 — Recognition: Match detected faces against known person
                             embeddings stored in IrisDB (via DeepFace CNN)
    """

    @classmethod
    async def detect_and_recognize(
        cls,
        image_path: str,
        known_people: List[Dict[str, Any]],
        # [{"person_id": "...", "face_photo_path": "...", "name": "..."}]
    ) -> List[FaceRecognitionResult]:
        """
        Detect faces in the image and attempt to match each one
        against the known_people database.
        """
        try:
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                None, cls._recognize_sync, image_path, known_people
            )
            return results
        except Exception as exc:
            log.error("face_recognition_failed", error=str(exc))
            return []

    @classmethod
    def _recognize_sync(
        cls,
        image_path: str,
        known_people: List[Dict[str, Any]],
    ) -> List[FaceRecognitionResult]:
        """Synchronous face recognition (runs in thread pool)."""
        import cv2
        import numpy as np

        results: List[FaceRecognitionResult] = []
        image = cv2.imread(image_path)
        if image is None:
            log.warning("face_recog_image_not_readable", path=image_path)
            return results

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # ── Stage 1: Face Detection ───────────────────────────
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        face_cascade = cv2.CascadeClassifier(cascade_path)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )

        if len(faces) == 0:
            log.debug("face_recog_no_faces_detected", path=image_path)
            return results

        log.info("face_recog_detected", count=len(faces), path=image_path)

        # ── Stage 2: Recognition ─────────────────────────────
        # Use DeepFace for CNN-based embedding comparison
        if not known_people:
            # No known people → return unidentified faces
            for _ in faces:
                results.append(FaceRecognitionResult(
                    person_id=None, full_name=None,
                    confidence=0.0, matched=False
                ))
            return results

        try:
            from deepface import DeepFace
            for (x, y, w, h) in faces:
                # Crop the detected face
                face_roi = image[y:y+h, x:x+w]
                best_match = None
                best_score = 0.0

                for person in known_people:
                    ref_path = person.get("face_photo_path")
                    if not ref_path or not os.path.exists(ref_path):
                        continue
                    try:
                        verify_result = DeepFace.verify(
                            img1_path=face_roi,
                            img2_path=ref_path,
                            enforce_detection=False,
                            model_name="Facenet512",
                            distance_metric="cosine",
                        )
                        confidence = 1.0 - verify_result.get("distance", 1.0)
                        if verify_result.get("verified") and confidence > best_score:
                            best_score = confidence
                            best_match = person
                    except Exception:
                        continue

                if best_match and best_score >= settings.FACE_RECOGNITION_THRESHOLD:
                    results.append(FaceRecognitionResult(
                        person_id=best_match["person_id"],
                        full_name=best_match["name"],
                        confidence=round(best_score, 4),
                        matched=True,
                    ))
                else:
                    results.append(FaceRecognitionResult(
                        person_id=None, full_name=None,
                        confidence=round(best_score, 4),
                        matched=False,
                    ))
        except ImportError:
            log.warning("deepface_not_installed_falling_back_to_opencv")
            # Simple fallback: mark all faces as unknown
            for _ in faces:
                results.append(FaceRecognitionResult(
                    person_id=None, full_name=None,
                    confidence=0.0, matched=False,
                ))

        return results

    @classmethod
    async def extract_face_embedding(cls, image_path: str) -> Optional[List[float]]:
        """
        Extract a 512-d face embedding for a new person registration.
        Stored in IrisDB for future recognition.
        """
        try:
            loop = asyncio.get_event_loop()
            embedding = await loop.run_in_executor(
                None, cls._embed_face_sync, image_path
            )
            return embedding
        except Exception as exc:
            log.error("face_embed_failed", error=str(exc))
            return None

    @classmethod
    def _embed_face_sync(cls, image_path: str) -> Optional[List[float]]:
        from deepface import DeepFace
        result = DeepFace.represent(
            img_path=image_path,
            model_name="Facenet512",
            enforce_detection=False,
        )
        if result:
            return result[0]["embedding"]
        return None


# ════════════════════════════════════════════════════════════
#  FULL PIPELINE ORCHESTRATOR
# ════════════════════════════════════════════════════════════
class MemoryPipeline:
    """
    Orchestrates the full AI pipeline for a new memory upload.

    Input:  photo file + optional audio file + user description + user_id
    Output: ProcessingResult with all AI-generated content + vector_id

    Steps:
      1. Face Detection (OpenCV) → find faces
      2. Face Recognition (DeepFace) → match to known people
      3. Image-to-Text (Qwen) → photo_summary
      4. Speech-to-Text (Whisper) → voice_transcript
      5. Combine all text → combined_text
      6. Embed combined_text (OpenAI)
      7. Store in IrisDB (vector_db)
    """

    @classmethod
    async def process(
        cls,
        memory_id: str,
        user_id: str,
        image_path: Optional[str],
        audio_path: Optional[str],
        description: Optional[str],
        known_people: List[Dict[str, Any]],
    ) -> ProcessingResult:
        log.info("pipeline_start", memory_id=memory_id, user_id=user_id)

        photo_summary = ""
        voice_transcript = ""
        detected_faces: List[FaceRecognitionResult] = []
        detected_names: List[str] = []

        # ── Step 1 & 2: Face Detection + Recognition ─────────
        if image_path:
            log.info("pipeline_face_recognition", memory_id=memory_id)
            detected_faces = await FaceRecognitionService.detect_and_recognize(
                image_path, known_people
            )
            detected_names = [
                f.full_name for f in detected_faces
                if f.matched and f.full_name
            ]
            log.info("pipeline_faces_found", names=detected_names)

        # ── Step 3: Image-to-Text (Qwen) ─────────────────────
        if image_path:
            log.info("pipeline_qwen_describe", memory_id=memory_id)
            photo_summary = await QwenService.describe_image(
                image_path,
                known_faces=detected_names,
            )

        # ── Step 4: Speech-to-Text (Whisper) ─────────────────
        if audio_path:
            log.info("pipeline_whisper_transcribe", memory_id=memory_id)
            voice_transcript = await WhisperService.transcribe_file(audio_path)

        # ── Step 5: Combine text ──────────────────────────────
        parts = filter(None, [photo_summary, voice_transcript, description])
        combined_text = " | ".join(parts).strip()

        if not combined_text:
            log.warning("pipeline_no_text_generated", memory_id=memory_id)
            return ProcessingResult(
                success=False,
                error="No content could be extracted from the memory.",
            )

        # ── Step 6: Embed ─────────────────────────────────────
        log.info("pipeline_embedding", memory_id=memory_id)
        embedding = await EmbeddingService.embed(combined_text)

        # ── Step 7: Store in Vector DB ────────────────────────
        from app.services.vector_db import store_memory_vector
        log.info("pipeline_storing_vector", memory_id=memory_id)
        vector_id = await store_memory_vector(
            memory_id=memory_id,
            user_id=user_id,
            combined_text=combined_text,
            embedding=embedding,
            extra_metadata={
                "title": "",
                "has_photo": str(bool(image_path)),
                "has_audio": str(bool(audio_path)),
                "detected_people": ",".join(detected_names),
            },
        )

        log.info("pipeline_complete", memory_id=memory_id, vector_id=vector_id)
        return ProcessingResult(
            success=True,
            photo_summary=photo_summary,
            voice_transcript=voice_transcript,
            combined_text=combined_text,
            detected_faces=detected_faces,
            vector_id=vector_id,
        )

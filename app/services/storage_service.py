"""
EVOCA — File Storage Service
Handles photo and audio uploads for memories and person faces.

Backends:
  - LOCAL (dev): saves to LOCAL_STORAGE_PATH on disk
  - S3 (prod):   uploads to AWS S3 buckets

Returns a URL string that is saved in PostgreSQL and
passed to the AI pipeline for processing.
"""
import os
import uuid
import aiofiles
from pathlib import Path
from typing import Optional, Literal
from fastapi import UploadFile
import structlog

from app.core.config import settings

log = structlog.get_logger(__name__)

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/heic"}
ALLOWED_AUDIO_TYPES = {"audio/mpeg", "audio/wav", "audio/webm", "audio/ogg",
                        "audio/mp4", "audio/m4a", "audio/flac"}
MAX_IMAGE_SIZE = 20 * 1024 * 1024   # 20 MB
MAX_AUDIO_SIZE = 100 * 1024 * 1024  # 100 MB

MediaType = Literal["photo", "audio", "face"]


class StorageService:

    @classmethod
    async def upload(
        cls,
        file: UploadFile,
        media_type: MediaType,
        user_id: str,
        entity_id: Optional[str] = None,
    ) -> tuple[str, str]:
        """
        Upload a file and return (url, local_path).

        Args:
            file:       FastAPI UploadFile
            media_type: "photo" | "audio" | "face"
            user_id:    owner user ID (for folder structure)
            entity_id:  memory_id or person_id (optional)

        Returns:
            (url, local_path) — url is stored in DB, local_path used by AI pipeline
        """
        cls._validate(file, media_type)

        ext = cls._extension(file.filename, file.content_type)
        file_name = f"{entity_id or uuid.uuid4()}{ext}"
        contents = await file.read()

        if settings.USE_LOCAL_STORAGE:
            url, path = await cls._save_local(contents, media_type, user_id, file_name)
        else:
            url, path = await cls._upload_s3(contents, media_type, user_id, file_name)

        log.info("file_uploaded", media_type=media_type, url=url, size=len(contents))
        return url, path

    @classmethod
    async def upload_bytes(
        cls,
        data: bytes,
        suffix: str,
        media_type: MediaType,
        user_id: str,
        entity_id: Optional[str] = None,
    ) -> tuple[str, str]:
        """Upload raw bytes (e.g., voice from browser MediaRecorder)."""
        file_name = f"{entity_id or uuid.uuid4()}{suffix}"
        if settings.USE_LOCAL_STORAGE:
            return await cls._save_local(data, media_type, user_id, file_name)
        return await cls._upload_s3(data, media_type, user_id, file_name)

    # ── Local storage ──────────────────────────────────────────
    @classmethod
    async def _save_local(
        cls,
        data: bytes,
        media_type: MediaType,
        user_id: str,
        file_name: str,
    ) -> tuple[str, str]:
        base = Path(settings.LOCAL_STORAGE_PATH)
        folder = base / media_type / user_id
        folder.mkdir(parents=True, exist_ok=True)

        file_path = folder / file_name
        async with aiofiles.open(file_path, "wb") as f:
            await f.write(data)

        # URL served by FastAPI static files at /media/...
        url = f"/media/{media_type}/{user_id}/{file_name}"
        return url, str(file_path)

    # ── S3 storage ────────────────────────────────────────────
    @classmethod
    async def _upload_s3(
        cls,
        data: bytes,
        media_type: MediaType,
        user_id: str,
        file_name: str,
    ) -> tuple[str, str]:
        import boto3
        from botocore.exceptions import BotoCoreError

        bucket = settings.S3_BUCKET_PHOTOS if media_type in ("photo", "face") \
            else settings.S3_BUCKET_AUDIO
        key = f"{media_type}/{user_id}/{file_name}"

        s3 = boto3.client(
            "s3",
            region_name=settings.AWS_REGION,
            aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
            aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
        )
        s3.put_object(
            Bucket=bucket,
            Key=key,
            Body=data,
            ContentType=cls._content_type(file_name),
        )
        url = f"https://{bucket}.s3.{settings.AWS_REGION}.amazonaws.com/{key}"
        return url, key

    # ── Helpers ────────────────────────────────────────────────
    @staticmethod
    def _validate(file: UploadFile, media_type: MediaType):
        from fastapi import HTTPException, status
        ct = file.content_type or ""
        if media_type in ("photo", "face") and ct not in ALLOWED_IMAGE_TYPES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid image type: {ct}. Allowed: {ALLOWED_IMAGE_TYPES}",
            )
        if media_type == "audio" and ct not in ALLOWED_AUDIO_TYPES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid audio type: {ct}. Allowed: {ALLOWED_AUDIO_TYPES}",
            )

    @staticmethod
    def _extension(filename: Optional[str], content_type: Optional[str]) -> str:
        ext_map = {
            "image/jpeg": ".jpg", "image/png": ".png",
            "image/webp": ".webp", "audio/mpeg": ".mp3",
            "audio/wav": ".wav", "audio/webm": ".webm",
            "audio/ogg": ".ogg", "audio/mp4": ".m4a",
        }
        if filename and "." in filename:
            return Path(filename).suffix.lower()
        return ext_map.get(content_type or "", ".bin")

    @staticmethod
    def _content_type(filename: str) -> str:
        suffix = Path(filename).suffix.lower()
        ct_map = {
            ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".png": "image/png", ".webp": "image/webp",
            ".mp3": "audio/mpeg", ".wav": "audio/wav",
            ".webm": "audio/webm", ".ogg": "audio/ogg",
            ".m4a": "audio/mp4",
        }
        return ct_map.get(suffix, "application/octet-stream")

    @classmethod
    def local_path_from_url(cls, url: str) -> Optional[str]:
        """Convert a /media/... URL back to an absolute filesystem path."""
        if url.startswith("/media/"):
            relative = url[len("/media/"):]
            return str(Path(settings.LOCAL_STORAGE_PATH) / relative)
        return None

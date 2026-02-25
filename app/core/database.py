"""
EVOCA — Database Engine & Session Management
Async SQLAlchemy setup with connection pooling.
"""
from typing import AsyncGenerator
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    AsyncEngine,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import NullPool
import structlog

from app.core.config import settings

log = structlog.get_logger(__name__)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""
    pass


def _build_engine() -> AsyncEngine:
    """Build async engine with env-appropriate settings."""
    kwargs: dict = {
        "echo": settings.DEBUG,
        "future": True,
    }
    if settings.is_production:
        kwargs.update({
            "pool_size": 20,
            "max_overflow": 40,
            "pool_pre_ping": True,
            "pool_recycle": 3600,
        })
    else:
        # NullPool is great for dev/test — no connection reuse issues
        kwargs["poolclass"] = NullPool

    return create_async_engine(settings.DATABASE_URL, **kwargs)


engine: AsyncEngine = _build_engine()

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI dependency that yields an async DB session.
    Automatically commits on success and rolls back on error.
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception as exc:
            await session.rollback()
            log.error("db_session_error", error=str(exc))
            raise
        finally:
            await session.close()


async def create_all_tables() -> None:
    """Create all tables — used during startup in dev/test."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    log.info("db_tables_created")


async def drop_all_tables() -> None:
    """Drop all tables — used in testing only."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    log.warning("db_tables_dropped")

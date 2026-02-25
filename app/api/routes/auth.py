"""
EVOCA — Auth Routes
POST /auth/register
POST /auth/login
POST /auth/refresh
GET  /auth/me
"""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
import structlog

from app.core.database import get_db
from app.core.security import (
    hash_password, verify_password,
    create_access_token, get_current_user,
)
from app.models.user import User
from app.schemas.schemas import (
    RegisterRequest, LoginRequest,
    TokenResponse, UserProfileResponse, OkResponse,
)

log = structlog.get_logger(__name__)
router = APIRouter(prefix="/auth", tags=["Auth"])


@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new patient account",
)
async def register(payload: RegisterRequest, db: AsyncSession = Depends(get_db)):
    # Check if email already exists
    existing = await db.execute(
        select(User).where(User.email == payload.email)
    )
    if existing.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user = User(
        email=payload.email,
        hashed_password=hash_password(payload.password),
        full_name=payload.full_name,
        phone=payload.phone,
        city=payload.city,
        date_of_birth=payload.date_of_birth,
        medical_conditions=[],
        medications=[],
    )
    db.add(user)
    await db.flush()

    token = create_access_token(subject=user.id)
    log.info("user_registered", user_id=user.id, email=user.email)

    return TokenResponse(
        access_token=token,
        user_id=user.id,
        full_name=user.full_name,
    )


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Login and receive a JWT token",
)
async def login(payload: LoginRequest, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(User).where(User.email == payload.email)
    )
    user = result.scalar_one_or_none()

    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This account has been disabled.",
        )

    token = create_access_token(subject=user.id)
    log.info("user_login", user_id=user.id)

    return TokenResponse(
        access_token=token,
        user_id=user.id,
        full_name=user.full_name,
    )


@router.get(
    "/me",
    response_model=UserProfileResponse,
    summary="Get currently authenticated user's profile",
)
async def get_me(current_user: User = Depends(get_current_user)):
    return current_user

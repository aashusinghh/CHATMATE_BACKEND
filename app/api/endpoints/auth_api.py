"""
app/api/endpoints/auth_api.py

Authentication endpoints (register, login, logout, me).
Uses centralized settings, dependencies, and clean HTTP error handling.
"""

import logging
from fastapi import APIRouter, HTTPException, Response, status, Depends
from fastapi.responses import JSONResponse
from supabase import Client

from app.schemas.auth_schema import LoginRequest, RegisterRequest
from app.core.security import hash_password, verify_password, create_access_token
from app.core.deps import get_current_user, get_db
from app.core.config import settings

auth_router = APIRouter()
logger = logging.getLogger(__name__)

COOKIE_MAX_AGE = settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60


def _set_auth_cookie(response: Response, token: str):
    response.set_cookie(
        key=settings.COOKIE_NAME,
        value=token,
        httponly=True,
        secure=settings.is_production,
        samesite="none" if settings.is_production else "lax",
        max_age=COOKIE_MAX_AGE,
        path="/",
    )


@auth_router.post("/auth/register", status_code=201)
async def register(body: RegisterRequest, db: Client = Depends(get_db)):
    try:
        existing = db.table("users").select("email").eq("email", body.email).execute()
    except Exception:
        logger.exception("Database connection error during registration check")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to reach authentication database. Please verify Supabase connection.",
        )

    if existing.data:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already registered")

    hashed = hash_password(body.password)
    try:
        db.table("users").insert({"email": body.email, "password_hash": hashed}).execute()
    except Exception:
        logger.exception("Failed to create user in database")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Could not create user")

    token = create_access_token({"sub": body.email})
    response = JSONResponse(
        status_code=status.HTTP_201_CREATED,
        content={"message": "Registered successfully", "user": {"email": body.email}},
    )
    _set_auth_cookie(response, token)
    return response


@auth_router.post("/auth/login")
async def login(body: LoginRequest, db: Client = Depends(get_db)):
    try:
        result = db.table("users").select("email, password_hash").eq("email", body.email).execute()
    except Exception:
        logger.exception("Database connection error during login")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to reach authentication database. Please verify Supabase connection.",
        )

    if not result.data:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")

    user = result.data[0]
    if not verify_password(body.password, user["password_hash"]):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")

    token = create_access_token({"sub": user["email"]})
    response = JSONResponse(
        status_code=status.HTTP_200_OK,
        content={"message": "Logged in", "user": {"email": user["email"]}},
    )
    _set_auth_cookie(response, token)
    return response


@auth_router.post("/auth/logout")
async def logout():
    response = JSONResponse(status_code=status.HTTP_200_OK, content={"message": "Logged out"})
    response.delete_cookie(key=settings.COOKIE_NAME, path="/")
    return response


@auth_router.get("/auth/me")
async def me(current_user: dict = Depends(get_current_user)):
    """Returns the currently authenticated user's info from the cookie."""
    return {"user": {"email": current_user["sub"]}}

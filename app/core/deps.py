"""
app/core/deps.py

FastAPI dependency injection functions.
Provides current user verification, database clients, and shared resources.
"""

from typing import Annotated, Optional
from fastapi import Cookie, HTTPException, status, Depends
from supabase import Client
from app.core.security import decode_access_token
from app.core.config import settings
from app.db.supabase import get_supabase


def get_current_user(
    token: Annotated[Optional[str], Cookie(alias=settings.COOKIE_NAME)] = None,
) -> dict:
    """Dependency: reads the httpOnly cookie and returns the decoded payload."""
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
        )
    payload = decode_access_token(token)
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
        )
    return payload


def get_db() -> Client:
    """Dependency: injects the connected Supabase client."""
    client = get_supabase()
    if not client:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service unavailable",
        )
    return client

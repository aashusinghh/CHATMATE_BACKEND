"""
app/db/supabase.py

Thread-safe Supabase client singleton management.
Uses centralized application settings.
"""

import logging
from typing import Optional
from supabase import create_client, Client
from app.core.config import settings

logger = logging.getLogger(__name__)

_supabase: Optional[Client] = None


def get_supabase() -> Optional[Client]:
    """Retrieve or initialize the Supabase client singleton."""
    global _supabase
    if _supabase is not None:
        return _supabase

    url = settings.SUPABASE_URL
    key = settings.SUPABASE_KEY

    if not url or not key:
        logger.warning("Supabase URL or Key missing in settings")
        return None

    try:
        _supabase = create_client(url, key)
        logger.info("Supabase connected successfully")
        return _supabase
    except Exception:
        logger.exception("Failed to connect to Supabase")
        return None

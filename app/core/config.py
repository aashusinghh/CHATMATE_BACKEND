"""
app/core/config.py

Centralized, type-safe application settings using Pydantic Settings.
Reads from environment variables and .env file.
"""

import os
from pathlib import Path
from typing import List, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache

# Resolve project root where .env lives
BASE_DIR = Path(__file__).resolve().parent.parent.parent
ENV_PATH = BASE_DIR / ".env"


class Settings(BaseSettings):
    # Environment & Server
    ENV: str = "development"
    DEV_ORIGIN: Optional[str] = "http://localhost:5173"
    PROD_ORIGIN: Optional[str] = "https://chatmate-frontend-beta.vercel.app"
    
    # Security & Auth
    JWT_SECRET_KEY: str = "change-me-in-production"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7  # 7 days
    COOKIE_NAME: str = "chatmate_access_token"

    # API Keys & Endpoints
    GROQ_API_KEY: Optional[str] = None
    OPENAI_API_BASE: str = "https://api.groq.com/openai/v1"
    DEFAULT_LLM_MODEL: str = "openai/gpt-oss-120b"
    FAST_LLM_MODEL: str = "openai/gpt-oss-120b"

    # Databases
    POSTGRES_URL: Optional[str] = None
    SUPABASE_URL: Optional[str] = None
    SUPABASE_KEY: Optional[str] = None

    # HuggingFace & Embeddings
    HUGGINGFACEHUB_API_TOKEN: Optional[str] = None
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-l6-v2"
    RERANKER_MODEL_NAME: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    EMBEDDING_BATCH_SIZE: int = 16
    DB_INSERT_BATCH_SIZE: int = 500

    # CORS
    @property
    def cors_origins(self) -> List[str]:
        origins = []
        if self.DEV_ORIGIN:
            origins.append(self.DEV_ORIGIN)
        if self.PROD_ORIGIN:
            origins.append(self.PROD_ORIGIN)
        if not origins:
            origins = ["http://localhost:3000", "http://localhost:5173"]
        return origins

    @property
    def is_production(self) -> bool:
        return self.ENV.lower() == "production"

    model_config = SettingsConfigDict(
        env_file=str(ENV_PATH) if ENV_PATH.exists() else ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()

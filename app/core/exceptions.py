"""
Stage-specific exceptions for document ingestion and RAG indexing.

Each exception carries a pipeline stage identifier, an HTTP status code, and
a safe user-facing message so API routes never leak raw SQL or tracebacks.
"""

from __future__ import annotations

from fastapi import status


class IngestionError(Exception):
    """Base exception for structured document ingestion failures."""

    stage: str = "ingestion"
    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR

    def __init__(
        self,
        user_message: str,
        *,
        stage: str | None = None,
        status_code: int | None = None,
        cause: Exception | None = None,
    ) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        if stage is not None:
            self.stage = stage
        if status_code is not None:
            self.status_code = status_code
        self.cause = cause


class DocumentParsingError(IngestionError):
    stage = "extraction"
    status_code = status.HTTP_422_UNPROCESSABLE_ENTITY


class EmptyDocumentContentError(IngestionError):
    stage = "validation"
    status_code = status.HTTP_422_UNPROCESSABLE_ENTITY


class ChunkingError(IngestionError):
    stage = "chunking"
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR


class EmbeddingGenerationError(IngestionError):
    stage = "embedding"
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE


class VectorStorageError(IngestionError):
    stage = "vector_storage"
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE

"""
app/services/retrieval_services.py

Hybrid retrieval (Dense PGVector + Sparse BM25) and Cross-Encoder Reranking.
Optimized for low latency:
- Pooled SQLAlchemy engine & cached PGVector stores (avoids repeated TCP/TLS & DDL checks)
- In-memory BM25 index cache per collection (invalidated on upload/delete)
- Batched query embedding & concurrent vector searches via asyncio.gather
- Batched Cross-Encoder reranking
"""

import asyncio
import json
import logging
import math
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import InterfaceError, OperationalError
from langchain_core.documents import Document
from langchain_postgres import PGVector
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langsmith import trace, traceable
from sentence_transformers import CrossEncoder

from app.core.config import settings
from app.core.exceptions import EmbeddingGenerationError, VectorStorageError
from app.services.bm25 import BM25Okapi
from app.utils.sanitization import clean_text, sanitize_documents

logger = logging.getLogger(__name__)

_embeddings: Optional[HuggingFaceEmbeddings] = None
_reranker: Optional[CrossEncoder] = None
_pg_engine: Optional[Engine] = None
_vector_stores: Dict[str, PGVector] = {}
_bm25_cache: Dict[str, Tuple[Optional[BM25Okapi], List[Document]]] = {}
_extension_checked: bool = False


def get_embeddings() -> HuggingFaceEmbeddings:
    """Singleton embedding model (prefers local cache to avoid hub network delays)."""
    global _embeddings
    if _embeddings is None:
        try:
            _embeddings = HuggingFaceEmbeddings(
                model_name=settings.EMBEDDING_MODEL_NAME,
                model_kwargs={"local_files_only": True},
            )
        except Exception:
            _embeddings = HuggingFaceEmbeddings(
                model_name=settings.EMBEDDING_MODEL_NAME,
            )
    return _embeddings


def get_reranker() -> Optional[CrossEncoder]:
    """Singleton cross-encoder reranker (prefers local cache to avoid hub network delays)."""
    global _reranker
    if _reranker is None:
        try:
            try:
                _reranker = CrossEncoder(settings.RERANKER_MODEL_NAME, local_files_only=True)
            except Exception:
                _reranker = CrossEncoder(settings.RERANKER_MODEL_NAME)
            logger.info("Cross-encoder reranker loaded successfully.")
        except Exception as e:
            logger.warning("Failed to load CrossEncoder reranker: %s", e)
            _reranker = None
    return _reranker


def get_pg_engine() -> Optional[Engine]:
    """Singleton pooled SQLAlchemy engine for PostgreSQL/PGVector."""
    global _pg_engine
    if _pg_engine is None and settings.POSTGRES_URL:
        _pg_engine = create_engine(
            settings.POSTGRES_URL,
            pool_size=5,
            max_overflow=10,
            pool_pre_ping=True,
            pool_recycle=1800,
        )
    return _pg_engine


def get_vector_store(collection_name: str) -> PGVector:
    """Cached factory for collection-scoped PGVector vector store."""
    global _extension_checked
    if collection_name in _vector_stores:
        return _vector_stores[collection_name]

    engine = get_pg_engine()
    connection = engine if engine is not None else settings.POSTGRES_URL
    store = PGVector(
        embeddings=get_embeddings(),
        collection_name=collection_name,
        connection=connection,
        create_extension=not _extension_checked,
    )
    _extension_checked = True
    _vector_stores[collection_name] = store
    return store


def invalidate_collection_cache(collection_name: str) -> None:
    """Invalidate cached BM25 index (and vector store if deleted) for a collection."""
    _bm25_cache.pop(collection_name, None)


def clear_collection_cache(collection_name: str) -> None:
    """Clear both BM25 and PGVector caches when a collection is deleted."""
    _bm25_cache.pop(collection_name, None)
    _vector_stores.pop(collection_name, None)


def _rollback_upload_sync(upload_id: str) -> int:
    """
    Compensating cleanup for a failed batched PGVector upload.
    Removes any chunks tagged with ``upload_id`` so partial batches leave no
    orphaned embeddings behind.
    """
    if not upload_id:
        return 0
    engine = get_pg_engine()
    if engine is None:
        return 0

    try:
        query = text(
            "DELETE FROM langchain_pg_embedding WHERE cmetadata->>'upload_id' = :upload_id"
        )
        with engine.begin() as conn:
            result = conn.execute(query, {"upload_id": upload_id})
            return int(result.rowcount or 0)
    except Exception as exc:
        logger.warning(
            "Compensating PGVector rollback failed (upload_id=%s, error_type=%s): %s",
            upload_id,
            type(exc).__name__,
            exc,
        )
        return 0


@traceable(
    name="ingestion.rollback_vectors",
    run_type="tool",
    process_inputs=lambda _: {},
    process_outputs=lambda removed: {"removed_rows": removed},
    exceptions_to_handle=(Exception,),
)
async def rollback_upload_vectors(collection_name: str, upload_id: str) -> int:
    """Invalidate caches and purge any partially committed vectors for ``upload_id``."""
    invalidate_collection_cache(collection_name)
    return await asyncio.to_thread(_rollback_upload_sync, upload_id)


def encode_texts_numpy(
    texts: List[str],
    *,
    batch_size: Optional[int] = None,
    normalize_embeddings: bool = False,
    embeddings_override: Optional[Any] = None,
    super_batch_size: int = 2048,
) -> np.ndarray:
    """
    Encode texts to a contiguous float32 NumPy matrix using length-sorted batching.

    Sorts within bounded super-batches to minimize transformer padding waste on CPU
    while keeping transient memory bounded, then restores the exact input order.
    Falls back seamlessly to ``embed_documents`` for custom/mock embedding objects.
    """
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    resolved_batch_size = max(1, int(batch_size or settings.EMBEDDING_BATCH_SIZE or 128))
    embeddings = embeddings_override if embeddings_override is not None else get_embeddings()
    client = getattr(embeddings, "_client", None)

    if client is None or not hasattr(client, "encode"):
        raw_vectors = embeddings.embed_documents(texts)
        matrix = np.asarray(raw_vectors, dtype=np.float32)
        if matrix.ndim == 2 and normalize_embeddings and matrix.shape[0] > 0:
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            safe_norms = np.where(norms > 0.0, norms, 1.0)
            matrix = matrix / safe_norms
        return matrix

    cleaned_texts = [t.replace("\n", " ") for t in texts]
    result: Optional[np.ndarray] = None
    step = max(resolved_batch_size, super_batch_size)

    for start in range(0, len(cleaned_texts), step):
        end = min(len(cleaned_texts), start + step)
        window = cleaned_texts[start:end]

        if len(window) > 1:
            order = sorted(range(len(window)), key=lambda idx: len(window[idx]))
            sorted_window = [window[idx] for idx in order]
        else:
            order = [0]
            sorted_window = window

        encoded = client.encode(
            sorted_window,
            batch_size=resolved_batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=normalize_embeddings,
        )
        encoded_arr = np.asarray(encoded, dtype=np.float32)
        if encoded_arr.ndim != 2 or encoded_arr.shape[0] != len(window):
            raise EmbeddingGenerationError("Embedding count mismatch during batch encoding.")

        if result is None:
            result = np.empty((len(cleaned_texts), encoded_arr.shape[1]), dtype=np.float32)
        elif encoded_arr.shape[1] != result.shape[1]:
            raise EmbeddingGenerationError("Inconsistent embedding dimensions across batch.")

        if len(window) > 1:
            for sorted_pos, orig_pos in enumerate(order):
                result[start + orig_pos] = encoded_arr[sorted_pos]
        else:
            result[start] = encoded_arr[0]

    return result if result is not None else np.empty((0, 0), dtype=np.float32)


def _validate_batch_for_postgres(
    batch: List[Document],
    upload_id: str,
    *,
    skip_text_sanitize: bool = False,
) -> Tuple[List[str], List[Dict[str, Any]], List[str], List[str]]:
    """
    Final validation gate before PostgreSQL insertion: verifies zero NUL bytes
    in text, IDs, and serialized JSONB metadata, plus finite JSON-safe values.
    """
    texts: List[str] = []
    metadatas: List[Dict[str, Any]] = []
    serialized_metadatas: List[str] = []
    ids: List[str] = []
    safe_upload_id = upload_id if skip_text_sanitize else clean_text(upload_id)

    for doc in batch:
        content = doc.page_content if skip_text_sanitize else clean_text(doc.page_content)
        if not content.strip():
            continue

        meta = dict(doc.metadata or {})
        meta["upload_id"] = safe_upload_id
        serialized_meta = json.dumps(meta, ensure_ascii=False, allow_nan=False)

        chunk_id = str(uuid.uuid4())
        if "\x00" in content or "\x00" in serialized_meta or "\x00" in chunk_id:
            raise VectorStorageError("Document chunk failed final PostgreSQL NUL-character check.")

        texts.append(content)
        metadatas.append(meta)
        serialized_metadatas.append(serialized_meta)
        ids.append(chunk_id)

    return texts, metadatas, serialized_metadatas, ids


def _resolve_collection_id_sync(collection_name: str) -> Optional[str]:
    engine = get_pg_engine()
    if engine is None:
        return None
    query = text("SELECT uuid::text FROM langchain_pg_collection WHERE name = :name LIMIT 1")
    with engine.connect() as conn:
        row = conn.execute(query, {"name": collection_name}).fetchone()
    return str(row[0]) if row and row[0] else None


def _bulk_insert_embeddings_sync(
    *,
    collection_id: str,
    ids: List[str],
    texts: List[str],
    vectors: np.ndarray,
    serialized_metadatas: List[str],
) -> int:
    """
    Insert pre-validated embeddings in a single plain multi-row INSERT transaction
    (no redundant collection lookup and no ON CONFLICT DO UPDATE for fresh UUIDs).
    Retries once on transient connection errors.
    """
    engine = get_pg_engine()
    if engine is None:
        raise VectorStorageError("PostgreSQL engine is unavailable for bulk insert.")

    placeholders: List[str] = []
    params: Dict[str, Any] = {"collection_id": collection_id}
    for idx, (rec_id, doc_text, vec_row, meta_json) in enumerate(
        zip(ids, texts, vectors, serialized_metadatas)
    ):
        vec_literal = "[" + ",".join(f"{float(v):.7g}" for v in vec_row) + "]"
        params[f"i{idx}"] = rec_id
        params[f"d{idx}"] = doc_text
        params[f"e{idx}"] = vec_literal
        params[f"m{idx}"] = meta_json
        placeholders.append(
            f"(:i{idx}, :collection_id, CAST(:e{idx} AS vector), :d{idx}, CAST(:m{idx} AS jsonb))"
        )

    stmt = text(
        "INSERT INTO langchain_pg_embedding (id, collection_id, embedding, document, cmetadata) "
        "VALUES " + ", ".join(placeholders)
    )

    last_err: Optional[Exception] = None
    for attempt in range(2):
        try:
            with engine.begin() as conn:
                conn.execute(stmt, params)
            return len(ids)
        except (OperationalError, InterfaceError) as exc:
            last_err = exc
            if attempt == 0:
                logger.warning("Transient DB error during bulk insert (retrying once): %s", exc)
                time.sleep(0.25)
                continue
            raise
    if last_err is not None:
        raise last_err
    return len(ids)


def _validate_vector_matrix(
    vectors: np.ndarray,
    expected_count: int,
    expected_dim: Optional[int],
) -> int:
    if not isinstance(vectors, np.ndarray) or vectors.ndim != 2 or vectors.shape[0] != expected_count:
        raise EmbeddingGenerationError("Embedding count mismatch during batch indexing.")
    dim = int(vectors.shape[1])
    if dim <= 0:
        raise EmbeddingGenerationError("Generated an empty embedding vector.")
    if expected_dim is not None and dim != expected_dim:
        raise EmbeddingGenerationError("Inconsistent embedding dimensions across batch.")
    if not bool(np.isfinite(vectors).all()):
        raise EmbeddingGenerationError("Generated embedding contains non-finite values.")
    return dim


async def validate_and_index_documents(
    collection_name: str,
    documents: List[Document],
    upload_id: str,
    batch_size: Optional[int] = None,
    vector_store_override: Optional[Any] = None,
    embeddings_override: Optional[Any] = None,
    already_sanitized: bool = False,
) -> Dict[str, Any]:
    """
    Final sanitization, length-sorted batch embedding, NumPy validation, and bulk
    PGVector insertion with compensating rollback on any failure.
    """
    if already_sanitized:
        cleaned_docs = [doc for doc in documents if doc.page_content and doc.page_content.strip()]
        boundary_nuls = 0
        empty_skipped = len(documents) - len(cleaned_docs)
    else:
        async with trace(
            "ingestion.final_sanitization",
            run_type="chain",
            inputs={"document_count": len(documents)},
            exceptions_to_handle=(Exception,),
        ) as sanitization_run:
            cleaned_docs, boundary_nuls, empty_skipped = sanitize_documents(documents)
            sanitization_run.end(outputs={
                "valid_document_count": len(cleaned_docs),
                "nul_chars_removed": boundary_nuls,
                "empty_documents_skipped": empty_skipped,
            })

    if not cleaned_docs:
        raise VectorStorageError("No valid non-empty document chunks remain to index.")

    vector_store = (
        vector_store_override
        if vector_store_override is not None
        else get_vector_store(collection_name=collection_name)
    )

    use_bulk_sql = (
        vector_store_override is None
        and embeddings_override is None
        and isinstance(vector_store, PGVector)
        and get_pg_engine() is not None
    )
    collection_id: Optional[str] = None
    if use_bulk_sql:
        try:
            collection_id = await asyncio.to_thread(_resolve_collection_id_sync, collection_name)
        except Exception as lookup_err:
            logger.warning("Collection lookup failed (%s); falling back to add_embeddings.", lookup_err)
        if not collection_id:
            use_bulk_sql = False

    emb_batch_size = max(1, int(settings.EMBEDDING_BATCH_SIZE or 128))
    db_batch_size = max(
        1,
        int(batch_size) if batch_size is not None else (settings.DB_INSERT_BATCH_SIZE if use_bulk_sql else 64),
    )

    indexed_chunks = 0
    expected_dim: Optional[int] = None
    total_encode_ms = 0.0
    total_db_ms = 0.0
    batch_count = 0

    try:
        if use_bulk_sql and collection_id is not None:
            # 1. Validate all chunks once
            async with trace(
                "ingestion.batch_validation",
                run_type="chain",
                inputs={"chunk_count": len(cleaned_docs)},
                exceptions_to_handle=(Exception,),
            ) as validation_run:
                texts, _, serialized_metadatas, ids = _validate_batch_for_postgres(
                    cleaned_docs,
                    upload_id=upload_id,
                    skip_text_sanitize=already_sanitized,
                )
                validation_run.end(outputs={"valid_chunk_count": len(texts)})

            if not texts:
                raise VectorStorageError("No valid non-empty document chunks remain to index.")

            # 2. Single global length-sorted batch encode + vectorized NumPy validation
            try:
                async with trace(
                    "ingestion.embedding_generation",
                    run_type="embedding",
                    inputs={"text_count": len(texts), "embedding_batch_size": emb_batch_size},
                    exceptions_to_handle=(Exception,),
                ) as embedding_run:
                    t0 = time.perf_counter()
                    matrix = await asyncio.to_thread(
                        encode_texts_numpy,
                        texts,
                        batch_size=emb_batch_size,
                        normalize_embeddings=False,
                    )
                    total_encode_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    expected_dim = _validate_vector_matrix(matrix, len(texts), expected_dim)
                    embedding_run.end(outputs={
                        "vector_count": int(matrix.shape[0]),
                        "dimension": expected_dim,
                        "encode_ms": total_encode_ms,
                    })
            except EmbeddingGenerationError:
                raise
            except Exception as emb_exc:
                raise EmbeddingGenerationError(
                    "Failed to generate embeddings for the uploaded document.",
                    cause=emb_exc,
                ) from emb_exc

            # 3. Bulk plain INSERT in large transactions (no redundant SELECT / ON CONFLICT)
            for start in range(0, len(texts), db_batch_size):
                end = min(len(texts), start + db_batch_size)
                batch_count += 1
                try:
                    async with trace(
                        "ingestion.vector_storage",
                        run_type="tool",
                        inputs={"chunk_count": end - start, "insert_mode": "bulk_sql"},
                        exceptions_to_handle=(Exception,),
                    ) as storage_run:
                        t_db = time.perf_counter()
                        await asyncio.to_thread(
                            _bulk_insert_embeddings_sync,
                            collection_id=collection_id,
                            ids=ids[start:end],
                            texts=texts[start:end],
                            vectors=matrix[start:end],
                            serialized_metadatas=serialized_metadatas[start:end],
                        )
                        batch_db_ms = round((time.perf_counter() - t_db) * 1000.0, 2)
                        total_db_ms += batch_db_ms
                        storage_run.end(outputs={
                            "stored_chunk_count": end - start,
                            "db_write_ms": batch_db_ms,
                        })
                except Exception as db_exc:
                    raise VectorStorageError(
                        "Database error while saving document vectors. Any partial changes were rolled back.",
                        cause=db_exc,
                    ) from db_exc
                indexed_chunks += end - start
        else:
            # Compatibility path for unit-test overrides and non-PGVector fallbacks
            for start in range(0, len(cleaned_docs), db_batch_size):
                batch = cleaned_docs[start : start + db_batch_size]
                async with trace(
                    "ingestion.batch_validation",
                    run_type="chain",
                    inputs={"batch_size": len(batch)},
                    exceptions_to_handle=(Exception,),
                ) as validation_run:
                    texts, metadatas, _, ids = _validate_batch_for_postgres(
                        batch,
                        upload_id=upload_id,
                        skip_text_sanitize=already_sanitized,
                    )
                    validation_run.end(outputs={"valid_chunk_count": len(texts)})
                if not texts:
                    continue

                batch_count += 1
                try:
                    async with trace(
                        "ingestion.embedding_generation",
                        run_type="embedding",
                        inputs={"text_count": len(texts), "embedding_batch_size": emb_batch_size},
                        exceptions_to_handle=(Exception,),
                    ) as embedding_run:
                        t0 = time.perf_counter()
                        matrix = await asyncio.to_thread(
                            encode_texts_numpy,
                            texts,
                            batch_size=emb_batch_size,
                            normalize_embeddings=False,
                            embeddings_override=embeddings_override,
                        )
                        batch_encode_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        total_encode_ms += batch_encode_ms
                        expected_dim = _validate_vector_matrix(matrix, len(texts), expected_dim)
                        validated_vectors = matrix.tolist()
                        embedding_run.end(outputs={
                            "vector_count": len(validated_vectors),
                            "dimension": expected_dim,
                            "encode_ms": batch_encode_ms,
                        })
                except EmbeddingGenerationError:
                    raise
                except Exception as emb_exc:
                    raise EmbeddingGenerationError(
                        "Failed to generate embeddings for the uploaded document.",
                        cause=emb_exc,
                    ) from emb_exc

                try:
                    async with trace(
                        "ingestion.vector_storage",
                        run_type="tool",
                        inputs={"chunk_count": len(texts), "insert_mode": "pgvector_add_embeddings"},
                        exceptions_to_handle=(Exception,),
                    ) as storage_run:
                        t_db = time.perf_counter()
                        await asyncio.to_thread(
                            vector_store.add_embeddings,
                            texts=texts,
                            embeddings=validated_vectors,
                            metadatas=metadatas,
                            ids=ids,
                        )
                        batch_db_ms = round((time.perf_counter() - t_db) * 1000.0, 2)
                        total_db_ms += batch_db_ms
                        storage_run.end(outputs={
                            "stored_chunk_count": len(texts),
                            "db_write_ms": batch_db_ms,
                        })
                except Exception as db_exc:
                    raise VectorStorageError(
                        "Database error while saving document vectors. Any partial changes were rolled back.",
                        cause=db_exc,
                    ) from db_exc

                indexed_chunks += len(texts)
    except Exception:
        rolled_back = await rollback_upload_vectors(collection_name, upload_id)
        logger.warning(
            "Rolled back partial upload (collection=%s, upload_id=%s, removed_rows=%d)",
            collection_name,
            upload_id,
            rolled_back,
        )
        raise

    invalidate_collection_cache(collection_name)
    return {
        "indexed_chunks": indexed_chunks,
        "boundary_nuls_removed": boundary_nuls,
        "empty_chunks_skipped": empty_skipped,
        "insert_mode": "bulk_sql" if use_bulk_sql else "pgvector_add_embeddings",
        "batch_count": batch_count,
        "embedding_batch_size": emb_batch_size,
        "db_batch_size": db_batch_size,
        "encode_ms": round(total_encode_ms, 2),
        "db_write_ms": round(total_db_ms, 2),
    }


def _delete_collection_sql_sync(collection_name: str) -> bool:
    """
    Delete a PGVector collection and all its embeddings in a single cascading SQL statement.
    Returns True if handled via SQL, False if fallback to PGVector client is needed.
    """
    engine = get_pg_engine()
    if engine is None:
        return False

    try:
        query = text("DELETE FROM langchain_pg_collection WHERE name = :collection_name")
        with engine.begin() as conn:
            conn.execute(query, {"collection_name": collection_name})
        return True
    except Exception as e:
        logger.warning("Direct SQL collection delete failed (%s), falling back to PGVector client.", e)
        return False


async def delete_collection_fast(collection_name: str) -> None:
    """
    Non-blocking PGVector collection deletion.
    Uses a single cascading SQL DELETE on langchain_pg_collection (avoiding PGVector.__init__
    overhead and dummy collection creation) and clears in-memory caches.
    """
    clear_collection_cache(collection_name)
    handled = await asyncio.to_thread(_delete_collection_sql_sync, collection_name)
    if not handled:
        try:
            vector_store = get_vector_store(collection_name=collection_name)
            await asyncio.to_thread(vector_store.delete_collection)
            clear_collection_cache(collection_name)
        except Exception as e:
            logger.warning("Fallback PGVector delete failed for %s: %s", collection_name, e)


def _list_indexed_documents_sync(collection_name: str) -> List[Dict[str, Any]]:
    """
    Query indexed document summaries directly from PGVector metadata so the UI
    stays consistent even if secondary document registry writes failed or lagged.
    """
    engine = get_pg_engine()
    if engine is None:
        return []

    try:
        query = text(
            """
            SELECT
                COALESCE(e.cmetadata->>'doc_title', 'Uploaded Document') AS doc_title,
                COUNT(*) AS chunk_count
            FROM langchain_pg_embedding e
            JOIN langchain_pg_collection c ON e.collection_id = c.uuid
            WHERE c.name = :collection_name
            GROUP BY COALESCE(e.cmetadata->>'doc_title', 'Uploaded Document')
            ORDER BY doc_title ASC
            """
        )
        with engine.connect() as conn:
            rows = conn.execute(query, {"collection_name": collection_name}).fetchall()

        return [
            {
                "id": f"pgv:{title}",
                "doc_title": title,
                "file_size_mb": 0.0,
                "chunk_count": int(cnt),
                "uploaded_at": "",
            }
            for title, cnt in rows
        ]
    except Exception as exc:
        logger.debug("PGVector document summary lookup skipped (%s): %s", collection_name, exc)
        return []


async def list_indexed_documents_summary(collection_name: str) -> List[Dict[str, Any]]:
    """Async wrapper for listing documents currently indexed in PGVector."""
    return await asyncio.to_thread(_list_indexed_documents_sync, collection_name)


def _fetch_collection_docs_sync(collection_name: str, limit: int = 400) -> List[Document]:
    """
    Fetch stored documents for BM25 directly via SQL without computing embeddings
    or vector cosine distances.
    """
    engine = get_pg_engine()
    if engine is not None:
        try:
            query = text(
                """
                SELECT e.document, e.cmetadata
                FROM langchain_pg_embedding e
                JOIN langchain_pg_collection c ON e.collection_id = c.uuid
                WHERE c.name = :collection_name
                LIMIT :limit
                """
            )
            with engine.connect() as conn:
                rows = conn.execute(
                    query, {"collection_name": collection_name, "limit": limit}
                ).fetchall()

            docs: List[Document] = []
            for doc_text, metadata in rows:
                if doc_text:
                    if isinstance(metadata, str):
                        try:
                            metadata = json.loads(metadata)
                        except Exception:
                            metadata = {}
                    docs.append(Document(page_content=doc_text, metadata=metadata or {}))
            return docs
        except Exception as e:
            logger.warning("Direct SQL corpus fetch failed (%s), falling back to vector store.", e)

    # Fallback: zero vector avoids running HuggingFace embedding inference
    vector_store = get_vector_store(collection_name)
    return vector_store.similarity_search_by_vector([0.0] * 384, k=limit)


async def get_or_build_bm25_index(
    collection_name: str,
    doc_filter: Optional[List[str]] = None,
) -> Tuple[Optional[BM25Okapi], List[Document]]:
    """
    Retrieve cached BM25 index for a collection, or build & cache it on first access.
    If doc_filter is active, builds a filtered BM25 index from the cached corpus in-memory
    with zero additional database calls.
    """
    if collection_name not in _bm25_cache:
        all_docs = await asyncio.to_thread(_fetch_collection_docs_sync, collection_name)
        bm25_index, bm25_docs = build_bm25_index(all_docs)
        _bm25_cache[collection_name] = (bm25_index, bm25_docs)
    else:
        bm25_index, bm25_docs = _bm25_cache[collection_name]

    if doc_filter and bm25_docs:
        filtered_docs = [d for d in bm25_docs if d.metadata.get("doc_title") in doc_filter]
        return build_bm25_index(filtered_docs)

    return bm25_index, bm25_docs


async def dense_search(
    queries: List[str],
    collection_name: str,
    k_per_query: int = 6,
    doc_filter: Optional[List[str]] = None,
) -> List[Document]:
    """
    Batch-embed all query variants in a single forward pass and execute
    PGVector similarity searches concurrently.
    """
    cleaned_queries = [clean_text(q).strip() for q in queries if clean_text(q).strip()]
    if not cleaned_queries:
        return []

    vector_store = get_vector_store(collection_name)
    embeddings = get_embeddings()

    search_kwargs: Dict = {"k": k_per_query}
    if doc_filter:
        search_kwargs["filter"] = {"doc_title": {"$in": doc_filter}}

    try:
        query_vectors = await asyncio.to_thread(embeddings.embed_documents, cleaned_queries)
    except Exception as e:
        logger.warning("Batch query embedding failed: %s", e)
        return []

    async def _search_one(vec: List[float]) -> List[Document]:
        try:
            return await asyncio.to_thread(
                vector_store.similarity_search_by_vector, vec, **search_kwargs
            )
        except Exception as e:
            logger.warning("Dense vector search failed: %s", e)
            return []

    results_per_query = await asyncio.gather(*(_search_one(vec) for vec in query_vectors))

    seen_contents = set()
    all_docs: List[Document] = []
    for results in results_per_query:
        for doc in results:
            content_hash = hash(doc.page_content.strip())
            if content_hash not in seen_contents:
                seen_contents.add(content_hash)
                all_docs.append(doc)

    return all_docs


def build_bm25_index(documents: List[Document]) -> Tuple[Optional[BM25Okapi], List[Document]]:
    if not documents:
        return None, []
    tokenized_corpus = [doc.page_content.lower().split() for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25, documents


def bm25_search(
    queries: List[str],
    bm25_index: BM25Okapi,
    bm25_docs: List[Document],
    k_per_query: int = 6,
) -> List[Document]:
    seen_contents = set()
    all_docs: List[Document] = []

    for query in queries:
        cleaned_query = clean_text(query).strip()
        if not cleaned_query:
            continue
        tokenized_query = cleaned_query.lower().split()
        scores = bm25_index.get_scores(tokenized_query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k_per_query]

        for idx in top_indices:
            if scores[idx] > 0:
                doc = bm25_docs[idx]
                content_hash = hash(doc.page_content.strip())
                if content_hash not in seen_contents:
                    seen_contents.add(content_hash)
                    all_docs.append(doc)

    return all_docs


async def hybrid_search(
    queries: List[str],
    collection_name: str,
    bm25_index: Optional[BM25Okapi] = None,
    bm25_docs: Optional[List[Document]] = None,
    dense_k: int = 6,
    sparse_k: int = 6,
    doc_filter: Optional[List[str]] = None,
) -> List[Document]:
    dense_task = dense_search(queries, collection_name, k_per_query=dense_k, doc_filter=doc_filter)

    if bm25_index is not None and bm25_docs is not None:
        sparse_task = asyncio.to_thread(bm25_search, queries, bm25_index, bm25_docs, sparse_k)
        dense_results, sparse_results = await asyncio.gather(dense_task, sparse_task)
    else:
        dense_results = await dense_task
        sparse_results = []

    seen = set()
    merged: List[Document] = []
    for doc in dense_results + sparse_results:
        h = hash(doc.page_content.strip())
        if h not in seen:
            seen.add(h)
            merged.append(doc)

    logger.info(
        "Hybrid search (%s): %d dense + %d sparse => %d unique docs",
        collection_name, len(dense_results), len(sparse_results), len(merged)
    )
    return merged


def rerank_documents(
    query: str,
    documents: List[Document],
    top_k: int = 4,
    max_candidates: int = 16,
) -> List[Document]:
    if not documents:
        return []

    candidates = documents[:max_candidates]
    reranker = get_reranker()
    if reranker is None:
        return candidates[:top_k]

    safe_query = clean_text(query)
    pairs = [[safe_query, clean_text(doc.page_content)] for doc in candidates]
    try:
        scores = reranker.predict(pairs, batch_size=16, show_progress_bar=False)
        scored_docs = list(zip(scores, candidates))
        scored_docs.sort(key=lambda x: x[0], reverse=True)

        reranked = []
        for score, doc in scored_docs[:top_k]:
            doc.metadata["rerank_score"] = float(score)
            reranked.append(doc)
        return reranked
    except Exception as e:
        logger.warning("Reranking failed: %s. Returning raw docs.", e)
        return candidates[:top_k]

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
import uuid
from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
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


def _validate_batch_for_postgres(
    batch: List[Document],
    upload_id: str,
) -> Tuple[List[str], List[Dict[str, Any]], List[str]]:
    """
    Final validation gate before PostgreSQL insertion: verifies zero NUL bytes
    in text, IDs, and serialized JSONB metadata, plus finite JSON-safe values.
    """
    texts: List[str] = []
    metadatas: List[Dict[str, Any]] = []
    ids: List[str] = []

    for doc in batch:
        content = clean_text(doc.page_content)
        if not content.strip():
            continue

        meta = dict(doc.metadata or {})
        meta["upload_id"] = clean_text(upload_id)
        serialized_meta = json.dumps(meta, ensure_ascii=False, allow_nan=False)

        chunk_id = str(uuid.uuid4())
        if "\x00" in content or "\x00" in serialized_meta or "\x00" in chunk_id:
            raise VectorStorageError("Document chunk failed final PostgreSQL NUL-character check.")

        texts.append(content)
        metadatas.append(json.loads(serialized_meta))
        ids.append(chunk_id)

    return texts, metadatas, ids


async def validate_and_index_documents(
    collection_name: str,
    documents: List[Document],
    upload_id: str,
    batch_size: int = 64,
    vector_store_override: Optional[Any] = None,
    embeddings_override: Optional[Any] = None,
) -> Dict[str, int]:
    """
    Final sanitization, embedding validation, and batched PGVector insertion.

    Validates all chunk strings, metadata JSON serializability, and embedding
    vectors prior to database writes, and executes a compensating rollback if
    any batch fails partway through.
    """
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

    embeddings = embeddings_override if embeddings_override is not None else get_embeddings()
    vector_store = (
        vector_store_override
        if vector_store_override is not None
        else get_vector_store(collection_name=collection_name)
    )

    indexed_chunks = 0
    expected_dim: Optional[int] = None

    try:
        for start in range(0, len(cleaned_docs), max(1, batch_size)):
            batch = cleaned_docs[start : start + max(1, batch_size)]
            async with trace(
                "ingestion.batch_validation",
                run_type="chain",
                inputs={"batch_size": len(batch)},
                exceptions_to_handle=(Exception,),
            ) as validation_run:
                texts, metadatas, ids = _validate_batch_for_postgres(batch, upload_id=upload_id)
                validation_run.end(outputs={"valid_chunk_count": len(texts)})
            if not texts:
                continue

            try:
                async with trace(
                    "ingestion.embedding_generation",
                    run_type="embedding",
                    inputs={"text_count": len(texts)},
                    exceptions_to_handle=(Exception,),
                ) as embedding_run:
                    vectors = await asyncio.to_thread(embeddings.embed_documents, texts)
                    embedding_run.end(outputs={
                        "vector_count": len(vectors) if isinstance(vectors, list) else 0,
                    })
            except Exception as emb_exc:
                raise EmbeddingGenerationError(
                    "Failed to generate embeddings for the uploaded document.",
                    cause=emb_exc,
                ) from emb_exc

            if not isinstance(vectors, list) or len(vectors) != len(texts):
                raise EmbeddingGenerationError("Embedding count mismatch during batch indexing.")

            validated_vectors: List[List[float]] = []
            for vec in vectors:
                float_vec = [float(v) for v in vec]
                if not float_vec:
                    raise EmbeddingGenerationError("Generated an empty embedding vector.")
                if expected_dim is None:
                    expected_dim = len(float_vec)
                elif len(float_vec) != expected_dim:
                    raise EmbeddingGenerationError("Inconsistent embedding dimensions across batch.")
                if not all(math.isfinite(v) for v in float_vec):
                    raise EmbeddingGenerationError("Generated embedding contains non-finite values.")
                validated_vectors.append(float_vec)

            try:
                async with trace(
                    "ingestion.vector_storage",
                    run_type="tool",
                    inputs={"chunk_count": len(texts)},
                    exceptions_to_handle=(Exception,),
                ) as storage_run:
                    await asyncio.to_thread(
                        vector_store.add_embeddings,
                        texts=texts,
                        embeddings=validated_vectors,
                        metadatas=metadatas,
                        ids=ids,
                    )
                    storage_run.end(outputs={"stored_chunk_count": len(texts)})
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

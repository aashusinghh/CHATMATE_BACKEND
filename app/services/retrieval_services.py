"""
app/services/retrieval_services.py

Hybrid retrieval (Dense PGVector + Sparse BM25) and Cross-Encoder Reranking.
"""

import os
import logging
from typing import Optional, List, Tuple
from langchain_core.documents import Document
from langchain_postgres import PGVector
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

from app.services.bm25 import BM25Okapi

logger = logging.getLogger(__name__)

_embeddings: Optional[HuggingFaceEmbeddings] = None
_reranker: Optional[CrossEncoder] = None


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-l6-v2",
        )
    return _embeddings


def get_reranker() -> Optional[CrossEncoder]:
    global _reranker
    if _reranker is None:
        try:
            _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            logger.info("Cross-encoder reranker loaded successfully.")
        except Exception as e:
            logger.warning("Failed to load CrossEncoder reranker: %s", e)
            _reranker = None
    return _reranker


def get_vector_store(collection_name: str) -> PGVector:
    return PGVector(
        embeddings=get_embeddings(),
        collection_name=collection_name,
        connection=os.environ.get("POSTGRES_URL"),
    )


async def dense_search(
    queries: List[str],
    collection_name: str,
    k_per_query: int = 6,
    doc_filter: Optional[List[str]] = None,
) -> List[Document]:
    vector_store = get_vector_store(collection_name)
    seen_contents = set()
    all_docs: List[Document] = []

    search_kwargs = {"k": k_per_query}
    if doc_filter:
        search_kwargs["filter"] = {"doc_title": {"$in": doc_filter}}

    for query in queries:
        try:
            results = vector_store.similarity_search(query, **search_kwargs)
            for doc in results:
                content_hash = hash(doc.page_content.strip())
                if content_hash not in seen_contents:
                    seen_contents.add(content_hash)
                    all_docs.append(doc)
        except Exception as e:
            logger.warning("Dense search failed for query '%s': %s", query[:50], e)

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
        tokenized_query = query.lower().split()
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
    dense_results = await dense_search(queries, collection_name, k_per_query=dense_k, doc_filter=doc_filter)

    sparse_results: List[Document] = []
    if bm25_index is not None and bm25_docs is not None:
        sparse_results = bm25_search(queries, bm25_index, bm25_docs, k_per_query=sparse_k)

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
) -> List[Document]:
    if not documents:
        return []

    reranker = get_reranker()
    if reranker is None:
        # Fallback to returning top documents if reranker model unavailable
        return documents[:top_k]

    pairs = [[query, doc.page_content] for doc in documents]
    try:
        scores = reranker.predict(pairs)
        scored_docs = list(zip(scores, documents))
        scored_docs.sort(key=lambda x: x[0], reverse=True)

        reranked = []
        for score, doc in scored_docs[:top_k]:
            doc.metadata["rerank_score"] = float(score)
            reranked.append(doc)
        return reranked
    except Exception as e:
        logger.warning("Reranking failed: %s. Returning raw docs.", e)
        return documents[:top_k]

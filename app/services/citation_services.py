"""
app/services/citation_services.py

Citation formatting and source metadata extraction for Advanced RAG.
"""

from typing import List, Dict, Any
from langchain_core.documents import Document
import logging

logger = logging.getLogger(__name__)


def build_cited_context(documents: List[Document]) -> str:
    """
    Format documents into a numbered context block with source document name and page.
    """
    if not documents:
        return "No relevant documents found."

    context_parts = []
    for i, doc in enumerate(documents):
        doc_title = doc.metadata.get("doc_title", "Uploaded Document")
        page = doc.metadata.get("page", "?")
        rerank_score = doc.metadata.get("rerank_score")

        header = f"[Source {i + 1}] (Document: {doc_title}, Page {page})"
        if rerank_score is not None:
            header += f" [Relevance: {rerank_score:.2f}]"

        context_parts.append(f"{header}\n{doc.page_content.strip()}")

    return "\n\n---\n\n".join(context_parts)


def build_source_list(documents: List[Document]) -> List[Dict[str, Any]]:
    """
    Build structured source descriptors for UI cards and SSE event dispatch.
    """
    sources: List[Dict[str, Any]] = []
    seen = set()

    for doc in documents:
        doc_title = doc.metadata.get("doc_title", "Document")
        page = doc.metadata.get("page", "?")
        key = f"{doc_title}:{page}"

        if key not in seen:
            seen.add(key)
            preview = doc.page_content[:180].strip()
            if len(doc.page_content) > 180:
                preview += "..."
            sources.append({
                "document": doc_title,
                "page": page,
                "preview": preview,
                "relevance_score": doc.metadata.get("rerank_score"),
            })

    return sources

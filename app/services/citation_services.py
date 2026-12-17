"""
app/services/citation_services.py

Citation formatting, cited-vs-candidate source reconciliation, and source metadata
extraction for Advanced RAG.
"""

import logging
import re
from typing import Any, Dict, List, Tuple
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

_SOURCE_TAG_RE = re.compile(r"\[(?:Source|Chunk)\s*(\d+)\]", re.IGNORECASE)
_NOT_FOUND_PHRASES = (
    "could not be found",
    "cannot be found",
    "not found in the provided",
    "not mentioned in the provided",
    "no relevant information",
    "does not contain sufficient details",
    "do not contain sufficient details",
    "insufficient information in the provided",
    "unable to find this information in the provided",
    "no relevant context available",
)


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
    Build structured source descriptors preserving 1-based citation_index and
    citation_indices matching the [Source N] tags given to the generator LLM.
    """
    sources: List[Dict[str, Any]] = []
    by_key: Dict[str, Dict[str, Any]] = {}

    for idx, doc in enumerate(documents):
        doc_title = doc.metadata.get("doc_title", "Document")
        page = doc.metadata.get("page", "?")
        key = f"{doc_title}:{page}"
        citation_num = idx + 1

        if key in by_key:
            by_key[key]["citation_indices"].append(citation_num)
            continue

        preview = doc.page_content[:180].strip()
        if len(doc.page_content) > 180:
            preview += "..."
        entry = {
            "citation_index": citation_num,
            "citation_indices": [citation_num],
            "document": doc_title,
            "page": page,
            "preview": preview,
            "relevance_score": doc.metadata.get("rerank_score"),
        }
        by_key[key] = entry
        sources.append(entry)

    return sources


def extract_cited_indices(answer: str) -> List[int]:
    """Return ordered unique 1-based source numbers referenced in ``answer``."""
    seen: set[int] = set()
    ordered: List[int] = []
    for match in _SOURCE_TAG_RE.finditer(answer or ""):
        num = int(match.group(1))
        if num not in seen:
            seen.add(num)
            ordered.append(num)
    return ordered


def _looks_like_not_found_answer(answer: str) -> bool:
    lowered = (answer or "").strip().lower()
    if not lowered:
        return True
    return any(phrase in lowered for phrase in _NOT_FOUND_PHRASES)


def filter_cited_sources(
    answer: str,
    all_sources: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Split retrieved candidate sources into:
    1. ``cited_sources`` actually supporting the accepted answer
    2. ``candidate_sources`` (remaining retrieved candidates not directly cited)

    If the answer states information was not found and includes no source tags,
    ``cited_sources`` is returned empty so misleading source cards are never shown.
    """
    if not all_sources:
        return [], []

    cited_indices = extract_cited_indices(answer)
    if cited_indices:
        cited: List[Dict[str, Any]] = []
        candidates: List[Dict[str, Any]] = []
        cited_set = set(cited_indices)

        for pos, src in enumerate(all_sources):
            indices = src.get("citation_indices") or [int(src.get("citation_index") or (pos + 1))]
            matching = [idx for idx in indices if idx in cited_set]
            primary_idx = matching[0] if matching else int(src.get("citation_index") or indices[0])
            enriched = {**src, "citation_index": primary_idx, "citation_indices": indices}
            if matching:
                cited.append(enriched)
            else:
                candidates.append(enriched)
        return cited, candidates

    if _looks_like_not_found_answer(answer):
        # Answer explicitly states the requested info was missing: do not display
        # unverified passages as citations; surface them only as candidates.
        return [], [
            {
                **src,
                "citation_index": int(src.get("citation_index") or (i + 1)),
                "citation_indices": src.get("citation_indices") or [int(src.get("citation_index") or (i + 1))],
            }
            for i, src in enumerate(all_sources)
        ]

    # If web search fallback produced a single unnumbered Web entry and the model answered from it
    if len(all_sources) == 1 and all_sources[0].get("document") == "Web Search (DuckDuckGo)":
        return [{**all_sources[0], "citation_index": 1, "citation_indices": [1]}], []

    # Model provided an answer without [Source N] tags despite having graded docs:
    # keep retrieved candidates distinct from explicitly cited sources.
    return [], [
        {
            **src,
            "citation_index": int(src.get("citation_index") or (i + 1)),
            "citation_indices": src.get("citation_indices") or [int(src.get("citation_index") or (i + 1))],
        }
        for i, src in enumerate(all_sources)
    ]

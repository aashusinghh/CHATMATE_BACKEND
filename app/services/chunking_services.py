"""
app/services/chunking_services.py

Advanced semantic & structural document chunking strategies:
1. Semantic Chunking (Cosine similarity drop boundary detection using embeddings)
2. Parent-Child Chunking (Retrieval on concise children, prompt context from parent blocks)
3. Metadata Enrichment (Per-chunk document title, page index, chunk size, summaries)
Reuses centralized LLM instances from llm_services and sanitization helpers.
"""

import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.services.llm_services import fast_llm_deterministic
from app.services.retrieval_services import get_embeddings
from app.utils.sanitization import (
    clean_text,
    sanitize_document,
    sanitize_documents,
    sanitize_filename,
)

logger = logging.getLogger(__name__)

# Reusing centralized deterministic fast LLM
_summary_llm = fast_llm_deterministic


def _cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    if v1.size == 0 or v2.size == 0:
        return 0.0
    if not (np.all(np.isfinite(v1)) and np.all(np.isfinite(v2))):
        return 0.0
    norm1 = float(np.linalg.norm(v1))
    norm2 = float(np.linalg.norm(v2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    sim = float(np.dot(v1, v2) / (norm1 * norm2))
    return sim if math.isfinite(sim) else 0.0


def semantic_chunk(
    documents: List[Document],
    threshold_percentile: float = 85.0,
    max_chunk_chars: int = 1200,
    min_chunk_chars: int = 150,
) -> List[Document]:
    """
    Pure Python semantic boundary chunker using sentence-transformer embeddings.
    Splits text on sentences, computes adjacent sentence similarity, and cuts
    at similarity drops (semantic shift points).
    """
    sanitized_input, _, _ = sanitize_documents(documents)
    if not sanitized_input:
        return []

    sentence_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=0,
        separators=[".\n", "\n\n", ".\r\n", ". ", "? ", "! ", "\n"],
    )
    fallback_splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chunk_chars,
        chunk_overlap=min(150, max(0, max_chunk_chars // 6)),
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: List[Document] = []
    embeddings = get_embeddings()

    for doc in sanitized_input:
        text = doc.page_content.strip()
        if not text:
            continue

        raw_sentences = [s.strip() for s in sentence_splitter.split_text(text) if s and s.strip()]
        if not raw_sentences:
            continue

        if len(raw_sentences) <= 2:
            if len(text) > max_chunk_chars:
                for piece in fallback_splitter.split_text(text):
                    cleaned_piece = piece.strip()
                    if cleaned_piece:
                        all_chunks.append(
                            Document(page_content=cleaned_piece, metadata=dict(doc.metadata))
                        )
            else:
                all_chunks.append(Document(page_content=text, metadata=dict(doc.metadata)))
            continue

        try:
            sentence_embeds = embeddings.embed_documents(raw_sentences)
            if len(sentence_embeds) != len(raw_sentences):
                raise ValueError("Sentence embedding count mismatch during semantic chunking")

            similarities: List[float] = []
            for i in range(len(sentence_embeds) - 1):
                sim = _cosine_similarity(
                    np.asarray(sentence_embeds[i], dtype=float),
                    np.asarray(sentence_embeds[i + 1], dtype=float),
                )
                similarities.append(sim)

            finite_sims = [s for s in similarities if math.isfinite(s)]
            threshold = (
                float(np.percentile(finite_sims, 100.0 - threshold_percentile))
                if finite_sims
                else 0.0
            )

            current_sentences = [raw_sentences[0]]
            current_len = len(raw_sentences[0])

            for i in range(len(similarities)):
                next_sentence = raw_sentences[i + 1]
                sim = similarities[i]

                # Split if similarity drops below threshold or max length exceeded
                should_split = (sim < threshold and current_len >= min_chunk_chars) or (
                    current_len + len(next_sentence) > max_chunk_chars
                )

                if should_split and current_sentences:
                    chunk_text = " ".join(current_sentences).strip()
                    if chunk_text:
                        all_chunks.append(
                            Document(page_content=chunk_text, metadata=dict(doc.metadata))
                        )
                    current_sentences = [next_sentence]
                    current_len = len(next_sentence)
                else:
                    current_sentences.append(next_sentence)
                    current_len += len(next_sentence)

            if current_sentences:
                chunk_text = " ".join(current_sentences).strip()
                if chunk_text:
                    all_chunks.append(
                        Document(page_content=chunk_text, metadata=dict(doc.metadata))
                    )

        except Exception as e:
            logger.warning("Semantic chunking failed on a page (%s): %s. Using recursive fallback.", type(e).__name__, e)
            recursive_fallback = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
            for piece in recursive_fallback.split_documents([doc]):
                if piece.page_content and piece.page_content.strip():
                    all_chunks.append(
                        Document(page_content=piece.page_content.strip(), metadata=dict(piece.metadata))
                    )

    return all_chunks


def parent_child_chunk(
    documents: List[Document],
    parent_chunk_size: int = 1800,
    child_chunk_size: int = 400,
    child_overlap: int = 60,
) -> Tuple[List[Document], Dict[str, Document]]:
    """
    Two-tier chunking:
    - Small child chunks for high-density embedding search
    - Parent chunks mapped for rich contextual synthesis
    """
    sanitized_input, _, _ = sanitize_documents(documents)
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=parent_chunk_size,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_chunk_size,
        chunk_overlap=child_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    parent_chunks = parent_splitter.split_documents(sanitized_input)
    parent_map: Dict[str, Document] = {}
    child_chunks: List[Document] = []

    for i, parent in enumerate(parent_chunks):
        if not parent.page_content.strip():
            continue
        parent_id = f"parent_{i}"
        parent_map[parent_id] = parent

        children = child_splitter.split_documents([parent])
        for child in children:
            if not child.page_content.strip():
                continue
            meta = dict(child.metadata)
            meta["parent_id"] = parent_id
            child_chunks.append(Document(page_content=child.page_content, metadata=meta))

    return child_chunks, parent_map


async def enrich_chunk_metadata(
    chunks: List[Document],
    doc_title: str,
    generate_summaries: bool = False,
    upload_id: Optional[str] = None,
) -> List[Document]:
    """
    Attach sanitized structured metadata (doc_title, source, chunk_index, page,
    upload_id, summary) to each non-empty chunk.
    """
    safe_title = sanitize_filename(doc_title)
    enriched: List[Document] = []

    for chunk in chunks:
        cleaned_chunk, _ = sanitize_document(chunk)
        if not cleaned_chunk.page_content.strip():
            continue

        meta = dict(cleaned_chunk.metadata)
        meta["doc_title"] = safe_title
        meta["source"] = safe_title
        meta["chunk_index"] = len(enriched)
        meta["char_count"] = len(cleaned_chunk.page_content)
        if upload_id:
            meta["upload_id"] = clean_text(upload_id)

        if "page" in meta:
            try:
                meta["page"] = max(1, int(meta["page"]))
            except (TypeError, ValueError):
                meta["page"] = 1

        enriched.append(Document(page_content=cleaned_chunk.page_content, metadata=meta))

    if generate_summaries and len(enriched) <= 40:
        for chunk in enriched:
            try:
                res = await _summary_llm.ainvoke(
                    f"Summarize in one brief sentence:\n\n{chunk.page_content[:400]}"
                )
                chunk.metadata["summary"] = clean_text(res.content).strip()
            except Exception:
                chunk.metadata["summary"] = ""
    else:
        for chunk in enriched:
            chunk.metadata["summary"] = ""

    return enriched

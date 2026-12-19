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
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.services.llm_services import fast_llm_deterministic
from app.services.retrieval_services import encode_texts_numpy, get_embeddings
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
    *,
    already_sanitized: bool = False,
    stats_out: Optional[Dict[str, Any]] = None,
) -> List[Document]:
    """
    Pure Python semantic boundary chunker using sentence-transformer embeddings.
    Splits all documents into sentences first, encodes all sentences across the
    document in length-sorted batches (normalized float32 NumPy), then computes
    vectorized adjacent cosine similarities per page to cut at semantic shifts.
    """
    if already_sanitized:
        sanitized_input = [d for d in documents if d.page_content and d.page_content.strip()]
    else:
        sanitized_input, _, _ = sanitize_documents(documents)

    if not sanitized_input:
        if stats_out is not None:
            stats_out.update({
                "input_doc_count": 0,
                "docs_embedded": 0,
                "total_sentences": 0,
                "embed_ms": 0.0,
                "similarity_ms": 0.0,
                "chunk_count": 0,
                "fallback_pages": 0,
            })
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

    # Phase A: Split every document upfront and flatten sentences needing embeddings
    per_doc_items: List[Tuple[Document, Optional[List[str]], Optional[Tuple[int, int]]]] = []
    flat_sentences: List[str] = []
    docs_embedded = 0

    for doc in sanitized_input:
        text = doc.page_content.strip()
        if not text:
            continue

        raw_sentences = [s.strip() for s in sentence_splitter.split_text(text) if s and s.strip()]
        if not raw_sentences:
            continue

        if len(raw_sentences) <= 2:
            per_doc_items.append((doc, None, None))
        else:
            start = len(flat_sentences)
            flat_sentences.extend(raw_sentences)
            end = len(flat_sentences)
            per_doc_items.append((doc, raw_sentences, (start, end)))
            docs_embedded += 1

    # Phase B: Encode all sentences globally in length-sorted batches (normalized float32)
    embed_ms = 0.0
    all_embeds: Optional[np.ndarray] = None
    fallback_pages = 0

    if flat_sentences:
        embeddings = get_embeddings()
        t_emb = time.perf_counter()
        try:
            all_embeds = encode_texts_numpy(
                flat_sentences,
                batch_size=settings.EMBEDDING_BATCH_SIZE,
                normalize_embeddings=True,
                embeddings_override=embeddings,
            )
            if all_embeds.ndim != 2 or all_embeds.shape[0] != len(flat_sentences):
                raise ValueError("Sentence embedding count mismatch during semantic chunking")
        except Exception as e:
            logger.warning(
                "Global batched semantic chunking failed (%s): %s. Using recursive fallback.",
                type(e).__name__,
                e,
            )
            all_embeds = None
        embed_ms = round((time.perf_counter() - t_emb) * 1000.0, 2)

    # Phase C: Vectorized per-page cosine similarity & boundary assembly
    t_sim = time.perf_counter()
    all_chunks: List[Document] = []
    recursive_fallback = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)

    for doc, raw_sentences, span in per_doc_items:
        if raw_sentences is None or span is None:
            text = doc.page_content.strip()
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

        if all_embeds is None:
            fallback_pages += 1
            for piece in recursive_fallback.split_documents([doc]):
                if piece.page_content and piece.page_content.strip():
                    all_chunks.append(
                        Document(page_content=piece.page_content.strip(), metadata=dict(piece.metadata))
                    )
            continue

        start, end = span
        doc_vecs = all_embeds[start:end]
        # Rows are L2-normalized; elementwise dot product equals cosine similarity
        sims_arr = np.sum(doc_vecs[:-1] * doc_vecs[1:], axis=1)
        finite_mask = np.isfinite(sims_arr)
        finite_sims = sims_arr[finite_mask]
        threshold = (
            float(np.percentile(finite_sims, 100.0 - threshold_percentile))
            if finite_sims.size > 0
            else 0.0
        )

        current_sentences = [raw_sentences[0]]
        current_len = len(raw_sentences[0])

        for i in range(sims_arr.size):
            next_sentence = raw_sentences[i + 1]
            sim = float(sims_arr[i]) if finite_mask[i] else 0.0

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

    similarity_ms = round((time.perf_counter() - t_sim) * 1000.0, 2)
    if stats_out is not None:
        stats_out.update({
            "input_doc_count": len(sanitized_input),
            "docs_embedded": docs_embedded,
            "total_sentences": len(flat_sentences),
            "embed_ms": embed_ms,
            "similarity_ms": similarity_ms,
            "chunk_count": len(all_chunks),
            "fallback_pages": fallback_pages,
        })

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
    *,
    already_sanitized: bool = False,
) -> List[Document]:
    """
    Attach sanitized structured metadata (doc_title, source, chunk_index, page,
    upload_id, summary) to each non-empty chunk.
    """
    safe_title = doc_title if already_sanitized else sanitize_filename(doc_title)
    safe_upload_id = (upload_id if already_sanitized else clean_text(upload_id)) if upload_id else None
    enriched: List[Document] = []

    for chunk in chunks:
        if already_sanitized:
            content = chunk.page_content
            if not content or not content.strip():
                continue
            meta = dict(chunk.metadata)
        else:
            cleaned_chunk, _ = sanitize_document(chunk)
            content = cleaned_chunk.page_content
            if not content.strip():
                continue
            meta = dict(cleaned_chunk.metadata)

        meta["doc_title"] = safe_title
        meta["source"] = safe_title
        meta["chunk_index"] = len(enriched)
        meta["char_count"] = len(content)
        if safe_upload_id:
            meta["upload_id"] = safe_upload_id

        if "page" in meta:
            try:
                meta["page"] = max(1, int(meta["page"]))
            except (TypeError, ValueError):
                meta["page"] = 1

        enriched.append(Document(page_content=content, metadata=meta))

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

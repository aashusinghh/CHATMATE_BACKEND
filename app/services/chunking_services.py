"""
app/services/chunking_services.py

Advanced semantic & structural document chunking strategies:
1. Semantic Chunking (Cosine similarity drop boundary detection using embeddings)
2. Parent-Child Chunking (Retrieval on concise children, prompt context from parent blocks)
3. Metadata Enrichment (Per-chunk document title, page index, chunk size, summaries)
"""

import os
import logging
from typing import List, Tuple, Dict
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from app.services.retrieval_services import get_embeddings

logger = logging.getLogger(__name__)

_summary_llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    temperature=0.0,
)


def _cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(v1, v2) / (norm1 * norm2))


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
    sentence_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=0,
        separators=[".\n", "\n\n", ".\r\n", ". ", "? ", "! ", "\n"],
    )

    all_chunks: List[Document] = []
    embeddings = get_embeddings()

    for doc in documents:
        text = doc.page_content.strip()
        if not text:
            continue

        raw_sentences = sentence_splitter.split_text(text)
        if len(raw_sentences) <= 2:
            all_chunks.append(doc)
            continue

        try:
            sentence_embeds = embeddings.embed_documents(raw_sentences)
            similarities = []
            for i in range(len(sentence_embeds) - 1):
                sim = _cosine_similarity(
                    np.array(sentence_embeds[i]), np.array(sentence_embeds[i + 1])
                )
                similarities.append(sim)

            threshold = float(np.percentile(similarities, 100.0 - threshold_percentile))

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
                    new_doc = Document(page_content=chunk_text, metadata=dict(doc.metadata))
                    all_chunks.append(new_doc)
                    current_sentences = [next_sentence]
                    current_len = len(next_sentence)
                else:
                    current_sentences.append(next_sentence)
                    current_len += len(next_sentence)

            if current_sentences:
                chunk_text = " ".join(current_sentences).strip()
                new_doc = Document(page_content=chunk_text, metadata=dict(doc.metadata))
                all_chunks.append(new_doc)

        except Exception as e:
            logger.warning("Semantic chunking failed on a page: %s. Using recursive fallback.", e)
            fallback_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
            all_chunks.extend(fallback_splitter.split_documents([doc]))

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

    parent_chunks = parent_splitter.split_documents(documents)
    parent_map: Dict[str, Document] = {}
    child_chunks: List[Document] = []

    for i, parent in enumerate(parent_chunks):
        parent_id = f"parent_{i}"
        parent_map[parent_id] = parent

        children = child_splitter.split_documents([parent])
        for child in children:
            child.metadata["parent_id"] = parent_id
            child_chunks.append(child)

    return child_chunks, parent_map


async def enrich_chunk_metadata(
    chunks: List[Document],
    doc_title: str,
    generate_summaries: bool = False,
) -> List[Document]:
    """
    Attach structured metadata (doc_title, chunk_index, page, summary) to each chunk.
    """
    for i, chunk in enumerate(chunks):
        chunk.metadata["doc_title"] = doc_title
        chunk.metadata["chunk_index"] = i
        chunk.metadata["char_count"] = len(chunk.page_content)

        if "page" in chunk.metadata:
            # Normalize 0-indexed page to 1-indexed for human readability
            try:
                chunk.metadata["page"] = int(chunk.metadata["page"]) + 1
            except Exception:
                pass

    if generate_summaries and len(chunks) <= 40:
        for chunk in chunks:
            try:
                res = await _summary_llm.ainvoke(
                    f"Summarize in one brief sentence:\n\n{chunk.page_content[:400]}"
                )
                chunk.metadata["summary"] = res.content.strip()
            except Exception:
                chunk.metadata["summary"] = ""
    else:
        for chunk in chunks:
            chunk.metadata["summary"] = ""

    return chunks

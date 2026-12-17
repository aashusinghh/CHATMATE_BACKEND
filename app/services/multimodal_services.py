"""
app/services/multimodal_services.py

Multi-modal & multi-format document parser:
- PDF with table structure extraction
- Plain text (.txt) & Markdown (.md)
- Tabular CSV (.csv)

Applies centralized encoding detection and text/metadata sanitization at extraction
time so NUL bytes (0x00), lone UTF-16 surrogates, and raw temp file paths never
propagate into semantic chunking or PostgreSQL storage.
"""

import asyncio
import csv
import io
import logging
from typing import Any, Dict, List, Tuple

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from app.core.exceptions import DocumentParsingError, EmptyDocumentContentError
from app.utils.sanitization import (
    clean_text,
    decode_text_bytes_with_stats,
    sanitize_documents,
    sanitize_filename,
)

logger = logging.getLogger(__name__)


def extract_tables_from_text(text: str, page_num: int, doc_title: str) -> List[Document]:
    """
    Extract structured tabular rows from document page text.

    ``page_num`` may be 0-indexed (from PyPDFLoader) or 1-indexed; emitted table
    documents always carry normalized 1-indexed ``page >= 1``.
    """
    cleaned_text = clean_text(text)
    if not cleaned_text.strip():
        return []

    one_based_page = max(1, int(page_num) + 1)
    safe_title = sanitize_filename(doc_title)
    tables: List[Document] = []
    lines = cleaned_text.split("\n")
    table_lines: List[str] = []
    in_table = False

    def _flush_table() -> None:
        if len(table_lines) >= 2:
            table_content = "\n".join(table_lines).strip()
            if table_content:
                tables.append(
                    Document(
                        page_content=f"[Table Page {one_based_page}]:\n{table_content}",
                        metadata={
                            "page": one_based_page,
                            "doc_title": safe_title,
                            "source": safe_title,
                            "content_type": "table",
                        },
                    )
                )

    for line in lines:
        if "|" in line or (len(line.split()) >= 3 and ("  " in line or "\t" in line)):
            in_table = True
            table_lines.append(line)
        elif in_table and line.strip() == "":
            _flush_table()
            table_lines = []
            in_table = False
        elif in_table:
            table_lines.append(line)

    if in_table:
        _flush_table()

    return tables


def _read_bytes_sync(file_path: str) -> bytes:
    with open(file_path, "rb") as f:
        return f.read()


def _load_pdf_sync(file_path: str, safe_title: str) -> Tuple[List[Document], int]:
    loader = PyPDFLoader(file_path)
    raw_docs = loader.load()
    page_count = len(raw_docs)
    normalized_docs: List[Document] = []

    for idx, doc in enumerate(raw_docs):
        meta = dict(doc.metadata or {})
        raw_page = meta.get("page", idx)
        try:
            zero_based_page = max(0, int(raw_page))
        except (TypeError, ValueError):
            zero_based_page = idx

        one_based_page = zero_based_page + 1
        meta["page"] = one_based_page
        meta["doc_title"] = safe_title
        meta["source"] = safe_title

        normalized_docs.append(Document(page_content=doc.page_content, metadata=meta))
        tables = extract_tables_from_text(doc.page_content, zero_based_page, safe_title)
        normalized_docs.extend(tables)

    return normalized_docs, page_count


async def load_document_with_stats(
    file_path: str,
    doc_title: str,
) -> Tuple[List[Document], Dict[str, Any]]:
    """
    Load and sanitize any supported document (PDF, TXT, MD, CSV) and return
    both the cleaned Documents and structured extraction diagnostics.
    """
    safe_title = sanitize_filename(doc_title)
    ext = safe_title.lower().rsplit(".", 1)[-1] if "." in safe_title else "txt"
    page_count = 1
    encoding_used = "pdf"
    decoded_nuls = 0

    try:
        if ext == "pdf":
            raw_docs, page_count = await asyncio.to_thread(_load_pdf_sync, file_path, safe_title)
        else:
            raw_bytes = await asyncio.to_thread(_read_bytes_sync, file_path)
            content, encoding_used, decoded_nuls = decode_text_bytes_with_stats(raw_bytes)

            if ext == "csv":
                rows: List[str] = []
                reader = csv.reader(io.StringIO(content))
                for row in reader:
                    cleaned_cells = [clean_text(cell).strip() for cell in row]
                    if any(cleaned_cells):
                        rows.append(" | ".join(cleaned_cells))
                formatted_csv = "\n".join(rows)
                raw_docs = [
                    Document(
                        page_content=formatted_csv,
                        metadata={
                            "doc_title": safe_title,
                            "source": safe_title,
                            "page": 1,
                            "content_type": "table",
                        },
                    )
                ]
            else:
                raw_docs = [
                    Document(
                        page_content=content,
                        metadata={
                            "doc_title": safe_title,
                            "source": safe_title,
                            "page": 1,
                        },
                    )
                ]
    except DocumentParsingError:
        raise
    except Exception as exc:
        logger.warning(
            "Document parsing failed (title=%s, format=%s, error_type=%s): %s",
            safe_title,
            ext,
            type(exc).__name__,
            exc,
        )
        raise DocumentParsingError(
            f"Could not read '{safe_title}'. Ensure the file is a valid, unencrypted {ext.upper()} document.",
            cause=exc,
        ) from exc

    sanitized_docs, nul_removed, empty_pages_skipped = sanitize_documents(raw_docs)
    extracted_chars = sum(len(doc.page_content) for doc in sanitized_docs)

    stats: Dict[str, Any] = {
        "doc_title": safe_title,
        "file_format": ext,
        "encoding": encoding_used,
        "page_count": max(1, page_count),
        "extracted_chars": extracted_chars,
        "nul_chars_removed": decoded_nuls + nul_removed,
        "empty_docs_skipped": empty_pages_skipped,
    }

    if not sanitized_docs or extracted_chars == 0:
        raise EmptyDocumentContentError(
            f"'{safe_title}' contains no extractable text (scanned images without OCR or empty file)."
        )

    return sanitized_docs, stats


async def load_any_document(file_path: str, doc_title: str) -> List[Document]:
    """
    Universal multi-format document loader returning sanitized Documents.
    """
    docs, _ = await load_document_with_stats(file_path=file_path, doc_title=doc_title)
    return docs

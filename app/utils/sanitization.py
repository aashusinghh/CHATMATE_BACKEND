"""
Centralized text, filename, metadata, and document sanitization utilities.

Protects downstream semantic chunking, embedding generation, JSON serialization,
and PostgreSQL / PGVector storage from prohibited NUL (0x00) characters, lone UTF-16
surrogates, non-finite JSON floats, and encoding anomalies while preserving
meaningful whitespace, multilingual Unicode, mathematical formulas, and tables.
"""

from __future__ import annotations

import math
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.documents import Document

# Remove non-printable C0/DEL control bytes except tab (\x09) and newline (\x0a).
# Form feed (\x0c) and carriage return (\x0d) are normalized to newlines beforehand.
_DISALLOWED_CONTROL_RE = re.compile(r"[\x01-\x08\x0b\x0e-\x1f\x7f]")


def sanitize_text(text: Any) -> Tuple[str, int]:
    """
    Sanitize text for safe processing and PostgreSQL UTF-8 storage.

    Removes NUL (0x00) characters, repairs invalid lone UTF-16 surrogates,
    normalizes line endings and form feeds, and strips stray binary control
    bytes while preserving Unicode symbols, math expressions, currency symbols,
    tabs, newlines, and table formatting.

    Returns:
        (cleaned_text, nul_chars_removed)
    """
    if text is None:
        return "", 0

    if not isinstance(text, str):
        text = str(text)

    nul_count = text.count("\x00")
    if nul_count:
        text = text.replace("\x00", "")

    # Strip BOM characters that sometimes survive decoding inside text/CSV cells
    if "\ufeff" in text:
        text = text.replace("\ufeff", "")

    # Normalize line endings and PDF form-feed page separators
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    if "\x0c" in text:
        text = text.replace("\x0c", "\n")

    # Strip other non-printable C0 control bytes (keeps \t and \n intact)
    text = _DISALLOWED_CONTROL_RE.sub("", text)

    # Ensure valid UTF-8 encoding (replaces lone UTF-16 surrogates such as \ud800)
    try:
        text.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        text = text.encode("utf-8", errors="replace").decode("utf-8")

    return text, nul_count


def clean_text(text: Any) -> str:
    """Convenience wrapper around ``sanitize_text`` returning only cleaned text."""
    cleaned, _ = sanitize_text(text)
    return cleaned


def decode_text_bytes_with_stats(raw_bytes: bytes) -> Tuple[str, str, int]:
    """
    Decode raw file bytes into sanitized UTF-8 text and report removed NUL chars.

    Handles UTF-8/UTF-16/UTF-32 BOMs as well as BOM-less UTF-16LE/BE files
    (which otherwise introduce embedded NUL bytes if read directly as UTF-8),
    then falls back cleanly through UTF-8, cp1252, and latin-1.

    Returns:
        (sanitized_text, detected_encoding, nul_chars_removed)
    """
    if not raw_bytes:
        return "", "empty", 0

    encoding_used = "utf-8"
    decoded: Optional[str] = None

    # 1. Explicit BOM checks
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        encoding_used = "utf-8-sig"
        decoded = raw_bytes.decode("utf-8-sig", errors="replace")
    elif raw_bytes.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        encoding_used = "utf-32"
        decoded = raw_bytes.decode("utf-32", errors="replace")
    elif raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        encoding_used = "utf-16"
        decoded = raw_bytes.decode("utf-16", errors="replace")

    # 2. Heuristic for BOM-less UTF-16LE / UTF-16BE (common in Windows CSV/TXT)
    if decoded is None and len(raw_bytes) >= 4:
        sample = raw_bytes[:4096]
        even_bytes = sample[0::2]
        odd_bytes = sample[1::2]
        if even_bytes and odd_bytes:
            even_nuls = even_bytes.count(0) / len(even_bytes)
            odd_nuls = odd_bytes.count(0) / len(odd_bytes)
            if odd_nuls > 0.25 and even_nuls < 0.05:
                try:
                    decoded = raw_bytes.decode("utf-16-le")
                    encoding_used = "utf-16-le"
                except UnicodeDecodeError:
                    decoded = None
            elif even_nuls > 0.25 and odd_nuls < 0.05:
                try:
                    decoded = raw_bytes.decode("utf-16-be")
                    encoding_used = "utf-16-be"
                except UnicodeDecodeError:
                    decoded = None

    # 3. Standard text encodings
    if decoded is None:
        for candidate in ("utf-8", "cp1252", "latin-1"):
            try:
                decoded = raw_bytes.decode(candidate, errors="strict")
                encoding_used = candidate
                break
            except UnicodeDecodeError:
                continue

    if decoded is None:
        encoding_used = "utf-8-replace"
        decoded = raw_bytes.decode("utf-8", errors="replace")

    cleaned, nul_count = sanitize_text(decoded)
    return cleaned, encoding_used, nul_count


def decode_text_bytes(raw_bytes: bytes) -> Tuple[str, str]:
    """Convenience wrapper returning ``(sanitized_text, detected_encoding)``."""
    cleaned, encoding_used, _ = decode_text_bytes_with_stats(raw_bytes)
    return cleaned, encoding_used


def sanitize_filename(filename: Optional[str], default: str = "uploaded_document") -> str:
    """
    Sanitize an uploaded filename, stripping paths and prohibited characters.
    """
    if not filename:
        return default

    # Handle both Windows and POSIX path separators regardless of host OS
    base = filename.replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = clean_text(base).strip()
    return cleaned or default


def _sanitize_metadata_value(value: Any) -> Tuple[Any, int]:
    """Recursively sanitize a metadata value for PostgreSQL JSONB storage."""
    if value is None or isinstance(value, (bool, int)):
        return value, 0

    if isinstance(value, float):
        # JSONB rejects NaN / Infinity floats
        return (value if math.isfinite(value) else None), 0

    if isinstance(value, str):
        return sanitize_text(value)

    if isinstance(value, dict):
        return sanitize_metadata(value)

    if isinstance(value, (list, tuple)):
        cleaned_list: List[Any] = []
        total_nuls = 0
        for item in value:
            cleaned_item, item_nuls = _sanitize_metadata_value(item)
            cleaned_list.append(cleaned_item)
            total_nuls += item_nuls
        return cleaned_list, total_nuls

    return sanitize_text(str(value))


def sanitize_metadata(metadata: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], int]:
    """
    Recursively sanitize metadata keys and values while preventing key collisions.

    Preserves numeric types, booleans, and valid nested structures.

    Returns:
        (sanitized_metadata_dict, total_nul_chars_removed)
    """
    if not metadata:
        return {}, 0

    cleaned: Dict[str, Any] = {}
    total_nuls = 0

    for raw_key, raw_val in metadata.items():
        key_str, key_nuls = sanitize_text(str(raw_key))
        key_str = key_str.strip()
        total_nuls += key_nuls
        if not key_str:
            continue

        cleaned_val, val_nuls = _sanitize_metadata_value(raw_val)
        total_nuls += val_nuls

        # Avoid silently overwriting an existing populated key if two keys collided after cleaning
        if key_str in cleaned and cleaned[key_str] not in (None, "", [], {}):
            if cleaned_val in (None, "", [], {}):
                continue
            # Preserve both values under a deterministic disambiguated suffix if distinct
            if cleaned[key_str] != cleaned_val:
                suffix = 2
                candidate_key = f"{key_str}_{suffix}"
                while candidate_key in cleaned:
                    suffix += 1
                    candidate_key = f"{key_str}_{suffix}"
                cleaned[candidate_key] = cleaned_val
                continue

        cleaned[key_str] = cleaned_val

    return cleaned, total_nuls


def sanitize_document(doc: Document) -> Tuple[Document, int]:
    """
    Return a sanitized copy of a LangChain Document and count removed NUL chars.
    """
    cleaned_content, content_nuls = sanitize_text(doc.page_content)
    cleaned_meta, meta_nuls = sanitize_metadata(doc.metadata)
    return Document(page_content=cleaned_content, metadata=cleaned_meta), (content_nuls + meta_nuls)


def sanitize_documents(docs: Sequence[Document]) -> Tuple[List[Document], int, int]:
    """
    Sanitize a sequence of Documents and drop documents whose content is empty.

    Returns:
        (sanitized_docs, total_nul_chars_removed, empty_docs_skipped)
    """
    sanitized: List[Document] = []
    total_nuls = 0
    empty_skipped = 0

    for doc in docs:
        cleaned_doc, doc_nuls = sanitize_document(doc)
        total_nuls += doc_nuls
        if not cleaned_doc.page_content.strip():
            empty_skipped += 1
            continue
        sanitized.append(cleaned_doc)

    return sanitized, total_nuls, empty_skipped

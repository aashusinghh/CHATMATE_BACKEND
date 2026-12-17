"""
Comprehensive regression & integration tests for ChatMate's document ingestion
pipeline, sanitization boundary, semantic chunking, batched PGVector indexing,
and compensating rollback on failures.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import tempfile
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi import UploadFile
from langchain_core.documents import Document

from app.api.endpoints.chat_api import create_upload_file
from app.core.exceptions import (
    DocumentParsingError,
    EmptyDocumentContentError,
    VectorStorageError,
)
from app.services.chunking_services import enrich_chunk_metadata, semantic_chunk
from app.services.multimodal_services import extract_tables_from_text, load_document_with_stats
from app.services.retrieval_services import (
    _rollback_upload_sync,
    validate_and_index_documents,
)
from app.utils.sanitization import (
    decode_text_bytes,
    sanitize_documents,
    sanitize_filename,
    sanitize_metadata,
    sanitize_text,
)


class _DeterministicFakeEmbeddings:
    """Offline deterministic 4D embeddings for fast chunking & retrieval tests."""

    def embed_documents(self, texts):
        vectors = []
        for idx, text in enumerate(texts):
            length = float(max(1, len(text)))
            checksum = float(sum(ord(c) for c in text[:32]) % 97 + 1)
            vectors.append([1.0 / length, checksum / 100.0, (idx + 1) / 10.0, 0.5])
        return vectors


class _InMemoryPGVectorStore:
    """In-memory stand-in for PGVector verifying add_embeddings & retrieval."""

    def __init__(self, fail_on_call: int | None = None) -> None:
        self.records: list[dict] = []
        self.call_count = 0
        self.fail_on_call = fail_on_call

    def add_embeddings(self, texts, embeddings, metadatas=None, ids=None, **kwargs):
        self.call_count += 1
        if self.fail_on_call is not None and self.call_count == self.fail_on_call:
            raise RuntimeError("Simulated PostgreSQL write failure mid-batch")

        metadatas = metadatas or [{} for _ in texts]
        ids = ids or [str(uuid.uuid4()) for _ in texts]
        for text, vec, meta, rec_id in zip(texts, embeddings, metadatas, ids):
            serialized = json.dumps(meta, allow_nan=False)
            if "\x00" in text or "\x00" in serialized or "\x00" in rec_id:
                raise ValueError("A string literal cannot contain NUL (0x00) characters.")
            self.records.append(
                {
                    "id": rec_id,
                    "text": text,
                    "embedding": vec,
                    "metadata": json.loads(serialized),
                }
            )
        return ids

    def delete_by_upload_id(self, upload_id: str) -> int:
        before = len(self.records)
        self.records = [r for r in self.records if r["metadata"].get("upload_id") != upload_id]
        return before - len(self.records)

    def search_by_keyword(self, keyword: str) -> list[Document]:
        return [
            Document(page_content=r["text"], metadata=r["metadata"])
            for r in self.records
            if keyword.lower() in r["text"].lower()
        ]


class TestSanitizationUtility(unittest.TestCase):
    def test_nul_character_positions_and_sequences(self):
        self.assertEqual(sanitize_text("Hello\x00World"), ("HelloWorld", 1))
        self.assertEqual(sanitize_text("\x00LeadingAndTrailing\x00"), ("LeadingAndTrailing", 2))
        self.assertEqual(sanitize_text("Multi\x00\x00\x00Nul"), ("MultiNul", 3))
        self.assertEqual(sanitize_text("\x00\x00\x00"), ("", 3))
        self.assertEqual(sanitize_text(None), ("", 0))

    def test_preserves_unicode_math_financial_and_tables(self):
        rich_text = (
            "Multilingual: नमस्ते 你好 café München\n"
            "Math: ∑_{i=1}^{n} x_i ≥ 0, Δ = β² - 4ac, √π ≈ 1.77245\n"
            "Finance: $1,250.50 | €900.00 | £450.25 | ₹12,500\n"
            "| Metric | Value |\n| --- | --- |\n| Revenue\t| $10M |"
        )
        cleaned, nul_count = sanitize_text(rich_text + "\x00")
        self.assertEqual(nul_count, 1)
        self.assertEqual(cleaned, rich_text)

    def test_repairs_lone_utf16_surrogates(self):
        text = "Valid prefix \ud800 valid suffix"
        cleaned, _ = sanitize_text(text)
        # Must encode strictly to UTF-8 without raising UnicodeEncodeError
        encoded = cleaned.encode("utf-8", errors="strict")
        self.assertIn(b"Valid prefix", encoded)
        self.assertIn(b"valid suffix", encoded)

    def test_metadata_sanitization_nested_and_json_safe(self):
        raw_meta = {
            "title\x00": "Report\x00 2026",
            "title": "Clean Report",
            "page": 3,
            "verified": True,
            "bad_float": float("nan"),
            "inf_float": float("inf"),
            "nested": {
                "author\x00": "Dr. A\x00",
                "tags": ["rag\x00", "\x00only_nul", {"sub\x00key": "ok\x00"}],
            },
        }
        cleaned, nul_count = sanitize_metadata(raw_meta)
        self.assertGreaterEqual(nul_count, 6)
        self.assertNotIn("title\x00", cleaned)
        self.assertEqual(cleaned["page"], 3)
        self.assertIs(cleaned["verified"], True)
        self.assertIsNone(cleaned["bad_float"])
        self.assertIsNone(cleaned["inf_float"])
        self.assertEqual(cleaned["nested"]["author"], "Dr. A")
        self.assertEqual(cleaned["nested"]["tags"][0], "rag")
        self.assertEqual(cleaned["nested"]["tags"][2]["subkey"], "ok")
        # Colliding keys preserved deterministically without dropping Clean Report
        self.assertIn("Clean Report", cleaned.values())
        json.dumps(cleaned, allow_nan=False)

    def test_decode_utf16le_bom_and_bomless_without_nul_leaks(self):
        sample = "ColA,ColB\nAlpha,100\nBeta,200"
        for enc in ("utf-16", "utf-16-le", "utf-16-be"):
            decoded, detected = decode_text_bytes(sample.encode(enc))
            self.assertNotIn("\x00", decoded)
            self.assertIn("Alpha", decoded)
            self.assertIn("200", decoded)
            self.assertTrue(detected.startswith("utf-16"))

    def test_sanitize_filename_strips_paths_and_nuls(self):
        self.assertEqual(
            sanitize_filename(r"C:\fakepath\annual_\x00report.pdf".replace("\\x00", "\x00")),
            "annual_report.pdf",
        )
        self.assertEqual(sanitize_filename("/tmp/notes\x00.md"), "notes.md")
        self.assertEqual(sanitize_filename("\x00  "), "uploaded_document")


class TestExtractionAndChunking(unittest.IsolatedAsyncioTestCase):
    def test_extract_tables_flushes_at_eof(self):
        page_text = "Intro paragraph.\n\nName | Dose | Unit\nMetformin | 500 | mg"
        tables = extract_tables_from_text(page_text, page_num=0, doc_title="rx\x00.pdf")
        self.assertEqual(len(tables), 1)
        self.assertEqual(tables[0].metadata["page"], 1)
        self.assertEqual(tables[0].metadata["doc_title"], "rx.pdf")
        self.assertIn("Metformin | 500 | mg", tables[0].page_content)

    async def test_load_txt_md_csv_with_nuls_and_utf16(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "metrics.csv")
            with open(csv_path, "wb") as f:
                f.write("Quarter,Revenue\nQ1,$1\x00.2M\nQ2,€950K\n".encode("utf-16-le"))

            csv_docs, stats = await load_document_with_stats(csv_path, "metrics\x00.csv")
            self.assertEqual(len(csv_docs), 1)
            self.assertNotIn("\x00", csv_docs[0].page_content)
            self.assertIn("Q1 | $1.2M", csv_docs[0].page_content)
            self.assertEqual(stats["doc_title"], "metrics.csv")

            md_path = os.path.join(tmpdir, "notes.md")
            with open(md_path, "wb") as f:
                f.write(b"# Title\x00\n\nFormula: \xe2\x88\x91 x_i \xe2\x89\xa5 0\x00\x00\n")

            md_docs, md_stats = await load_document_with_stats(md_path, "notes.md")
            self.assertEqual(md_stats["nul_chars_removed"], 3)
            self.assertIn("Formula: ∑ x_i ≥ 0", md_docs[0].page_content)

    async def test_load_pdf_sanitizes_nuls_and_preserves_one_based_pages(self):
        fake_pages = [
            Document(
                page_content="Page 1 \x00content.\nA | B\n1 | 2",
                metadata={"page": 0, "source": "/tmp/secret_temp_path.pdf", "creator\x00": "PDF\x00Gen"},
            ),
            Document(page_content="\x00   \x00", metadata={"page": 1, "source": "/tmp/secret_temp_path.pdf"}),
            Document(page_content="Page 3 content.", metadata={"page": 2, "source": "/tmp/secret_temp_path.pdf"}),
        ]

        mock_loader = MagicMock()
        mock_loader.load.return_value = fake_pages

        with patch("app.services.multimodal_services.PyPDFLoader", return_value=mock_loader):
            docs, stats = await load_document_with_stats("dummy.pdf", "clinical_trial.pdf")

        self.assertEqual(stats["page_count"], 3)
        self.assertEqual(stats["empty_docs_skipped"], 1)
        self.assertGreaterEqual(stats["nul_chars_removed"], 4)
        for doc in docs:
            self.assertNotIn("\x00", doc.page_content)
            self.assertEqual(doc.metadata["source"], "clinical_trial.pdf")
        pages = [d.metadata["page"] for d in docs]
        self.assertEqual(pages, [1, 1, 3])

        enriched = await enrich_chunk_metadata(docs, doc_title="clinical_trial.pdf", upload_id="up-1")
        self.assertEqual([d.metadata["page"] for d in enriched], [1, 1, 3])

    async def test_empty_and_parsing_error_raise_structured_exceptions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_txt = os.path.join(tmpdir, "empty.txt")
            with open(empty_txt, "wb") as f:
                f.write(b"\x00\x00   \n\t\x00")
            with self.assertRaises(EmptyDocumentContentError):
                await load_document_with_stats(empty_txt, "empty.txt")

        with patch("app.services.multimodal_services.PyPDFLoader", side_effect=RuntimeError("corrupt PDF")):
            with self.assertRaises(DocumentParsingError):
                await load_document_with_stats("bad.pdf", "bad.pdf")

    async def test_semantic_chunk_handles_oversized_single_sentence_and_empty_chunks(self):
        long_sentence = "word " * 400  # ~2000 chars without periods
        docs = [
            Document(page_content="\x00\x00   ", metadata={"page": 1}),
            Document(page_content=long_sentence + "\x00", metadata={"page": 1}),
            Document(
                page_content=(
                    "First topic sentence about cardiology. "
                    "Second sentence expanding on hypertension trials. "
                    "Third sentence switching to neural transformers. "
                    "Fourth sentence detailing attention heads."
                ),
                metadata={"page": 2},
            ),
        ]
        with patch("app.services.chunking_services.get_embeddings", return_value=_DeterministicFakeEmbeddings()):
            chunks = semantic_chunk(docs, max_chunk_chars=600)

        self.assertGreaterEqual(len(chunks), 3)
        for chunk in chunks:
            self.assertTrue(chunk.page_content.strip())
            self.assertNotIn("\x00", chunk.page_content)

    async def test_previously_clean_documents_remain_intact(self):
        clean_docs = [Document(page_content="Standard clean paragraph for RAG indexing.", metadata={"page": 1})]
        sanitized, nuls, skipped = sanitize_documents(clean_docs)
        self.assertEqual(nuls, 0)
        self.assertEqual(skipped, 0)
        self.assertEqual(sanitized[0].page_content, "Standard clean paragraph for RAG indexing.")


class TestBatchedIndexingAndRollback(unittest.IsolatedAsyncioTestCase):
    async def test_batched_indexing_and_retrieval_round_trip(self):
        store = _InMemoryPGVectorStore()
        embeddings = _DeterministicFakeEmbeddings()
        docs = [
            Document(
                page_content=f"Chunk {i} \x00with insulin resistance data.",
                metadata={"page": i + 1, "doc_title": "guide\x00.pdf", "bad\x00key": "val\x00"},
            )
            for i in range(5)
        ]

        stats = await validate_and_index_documents(
            collection_name="conv-1",
            documents=docs,
            upload_id="upload-ok",
            batch_size=2,
            vector_store_override=store,
            embeddings_override=embeddings,
        )

        self.assertEqual(stats["indexed_chunks"], 5)
        self.assertEqual(store.call_count, 3)  # 2 + 2 + 1 batches
        self.assertEqual(len(store.records), 5)

        retrieved = store.search_by_keyword("insulin resistance")
        self.assertEqual(len(retrieved), 5)
        self.assertEqual(retrieved[0].metadata["upload_id"], "upload-ok")

    async def test_batch_failure_triggers_compensating_rollback_and_preserves_prior_docs(self):
        store = _InMemoryPGVectorStore(fail_on_call=2)
        embeddings = _DeterministicFakeEmbeddings()

        # Pre-existing indexed document that MUST remain intact
        store.records.append(
            {
                "id": "existing-1",
                "text": "Previously indexed safe document.",
                "embedding": [0.1, 0.2, 0.3, 0.4],
                "metadata": {"upload_id": "prior-upload", "doc_title": "prior.pdf"},
            }
        )

        docs = [Document(page_content=f"New chunk {i}", metadata={"page": 1}) for i in range(4)]

        def fake_rollback(upload_id: str) -> int:
            return store.delete_by_upload_id(upload_id)

        with patch("app.services.retrieval_services._rollback_upload_sync", side_effect=fake_rollback):
            with self.assertRaises(VectorStorageError):
                await validate_and_index_documents(
                    collection_name="conv-1",
                    documents=docs,
                    upload_id="failed-upload",
                    batch_size=2,
                    vector_store_override=store,
                    embeddings_override=embeddings,
                )

        # Prior document remains untouched; batch 1 from failed upload was rolled back
        self.assertEqual(len(store.records), 1)
        self.assertEqual(store.records[0]["id"], "existing-1")

        # Retry with healthy store succeeds cleanly without duplicate records
        store.fail_on_call = None
        retry_stats = await validate_and_index_documents(
            collection_name="conv-1",
            documents=docs,
            upload_id="retry-upload",
            batch_size=2,
            vector_store_override=store,
            embeddings_override=embeddings,
        )
        self.assertEqual(retry_stats["indexed_chunks"], 4)
        self.assertEqual(len(store.records), 5)


class TestUploadEndpointFlow(unittest.IsolatedAsyncioTestCase):
    async def test_upload_endpoint_success_failure_and_retry(self):
        conv_id = uuid.uuid4()
        conv_str = str(conv_id)
        user_id = "user-123"

        # Mock Supabase Client
        inserted_rows: list[dict] = []
        mock_db = MagicMock()

        def table_router(table_name: str):
            tbl = MagicMock()
            if table_name == "conversations":
                tbl.select.return_value.eq.return_value.execute.return_value = SimpleNamespace(
                    data=[{"user_id": user_id, "conversation_id": conv_str, "mode": "rag"}]
                )
            elif table_name == "documents":
                def _insert(row):
                    ins = MagicMock()
                    ins.execute.side_effect = lambda: inserted_rows.append(row) or SimpleNamespace(data=[row])
                    return ins
                tbl.insert.side_effect = _insert
            return tbl

        mock_db.table.side_effect = table_router

        # 1. Simulate PGVector storage failure: response must return 503 safe message and NO registry row inserted
        upload_bad = UploadFile(
            filename="report.txt",
            file=io.BytesIO(b"First paragraph.\x00\x00 Second paragraph with clean content."),
        )
        with (
            patch("app.services.chunking_services.get_embeddings", return_value=_DeterministicFakeEmbeddings()),
            patch(
                "app.api.endpoints.chat_api.validate_and_index_documents",
                side_effect=VectorStorageError("Database error while saving document vectors."),
            ),
        ):
            with self.assertRaises(Exception) as ctx:
                await create_upload_file(
                    conversation_id=conv_id,
                    file=upload_bad,
                    current_user={"sub": user_id},
                    db=mock_db,
                )
            self.assertEqual(getattr(ctx.exception, "status_code", None), 503)
            self.assertNotIn("sqlalchemy", getattr(ctx.exception, "detail", "").lower())
            self.assertEqual(len(inserted_rows), 0)

        # 2. Retry same document with healthy store -> 200 OK & registered in documents table
        store = _InMemoryPGVectorStore()
        upload_retry = UploadFile(
            filename="report.txt",
            file=io.BytesIO(b"First paragraph.\x00\x00 Second paragraph with clean content."),
        )
        with (
            patch("app.services.chunking_services.get_embeddings", return_value=_DeterministicFakeEmbeddings()),
            patch("app.services.retrieval_services.get_embeddings", return_value=_DeterministicFakeEmbeddings()),
            patch("app.services.retrieval_services.get_vector_store", return_value=store),
        ):
            response = await create_upload_file(
                conversation_id=conv_id,
                file=upload_retry,
                current_user={"sub": user_id},
                db=mock_db,
            )

        body = json.loads(response.body.decode("utf-8"))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(body["document"], "report.txt")
        self.assertGreaterEqual(body["chunks"], 1)
        self.assertEqual(len(inserted_rows), 1)
        self.assertEqual(inserted_rows[0]["doc_title"], "report.txt")


if __name__ == "__main__":
    unittest.main()

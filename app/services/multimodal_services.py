"""
app/services/multimodal_services.py

Multi-modal & multi-format document parser:
- PDF with table structure extraction
- Plain text (.txt) & Markdown (.md)
- Tabular CSV (.csv)
"""

import os
import csv
import logging
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

logger = logging.getLogger(__name__)


def extract_tables_from_text(text: str, page_num: int, doc_title: str) -> List[Document]:
    """
    Extract structured tabular rows from document page text.
    """
    tables = []
    lines = text.split("\n")
    table_lines = []
    in_table = False

    for line in lines:
        if "|" in line or (len(line.split()) >= 3 and ("  " in line or "\t" in line)):
            in_table = True
            table_lines.append(line)
        elif in_table and line.strip() == "":
            if len(table_lines) >= 2:
                table_content = "\n".join(table_lines)
                tables.append(Document(
                    page_content=f"[Table Page {page_num + 1}]:\n{table_content}",
                    metadata={
                        "page": page_num + 1,
                        "doc_title": doc_title,
                        "content_type": "table",
                    }
                ))
            table_lines = []
            in_table = False
        elif in_table:
            table_lines.append(line)

    return tables


async def load_any_document(file_path: str, doc_title: str) -> List[Document]:
    """
    Universal multi-format document loader.
    """
    ext = doc_title.lower().rsplit(".", 1)[-1] if "." in doc_title else ""

    if ext == "pdf":
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        all_docs = list(docs)
        for doc in docs:
            page_num = doc.metadata.get("page", 0)
            tables = extract_tables_from_text(doc.page_content, page_num, doc_title)
            all_docs.extend(tables)
        return all_docs

    elif ext in ("txt", "md"):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        return [Document(page_content=content, metadata={"doc_title": doc_title, "page": 1})]

    elif ext == "csv":
        rows = []
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            for row in reader:
                rows.append(" | ".join(row))
        content = "\n".join(rows)
        return [Document(page_content=content, metadata={"doc_title": doc_title, "page": 1, "content_type": "table"})]

    else:
        # Default text fallback
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        return [Document(page_content=content, metadata={"doc_title": doc_title, "page": 1})]

"""
app/services/grading_services.py

LLM-as-judge services for Corrective RAG:
- grade_document_relevance: Per-document relevance grading
- check_hallucination: Verify generated response is grounded in retrieved context
"""

import os
import logging
from typing import Tuple, List
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

_grading_llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    temperature=0.0,
)

RELEVANCE_PROMPT = """You are a document relevance grader for a Retrieval-Augmented Generation (RAG) system.

Given a user question and a retrieved document excerpt, determine whether the document contains information that could help answer the question.

Rules:
- Reply with ONLY 'yes' or 'no'
- 'yes': The excerpt has relevant or partially relevant facts/context
- 'no': The excerpt has zero relevance to the user question
- Do not provide explanation or commentary

User Question: {question}

Document Excerpt:
{document}

Is this document relevant? (yes/no):"""

HALLUCINATION_PROMPT = """You are a hallucination evaluation judge for a RAG system.

Given the source document passages and a generated response, verify whether the response is fully grounded in and supported by the source documents.

Rules:
- Reply with ONLY 'grounded' or 'hallucinated'
- 'grounded': Factual claims made in the answer are supported by the provided source documents (or the response truthfully acknowledges missing info)
- 'hallucinated': The answer states facts, numbers, or conclusions contradictory to or completely unsupported by the source text
- Do not provide commentary

Source Documents:
{documents}

Generated Answer:
{answer}

Verdict (grounded/hallucinated):"""


async def grade_document_relevance(
    question: str,
    documents: List[Document],
) -> Tuple[List[Document], List[Document]]:
    prompt = ChatPromptTemplate.from_template(RELEVANCE_PROMPT)
    chain = prompt | _grading_llm

    relevant = []
    irrelevant = []

    for doc in documents:
        try:
            result = await chain.ainvoke({
                "question": question,
                "document": doc.page_content,
            })
            grade = result.content.strip().lower()
            if "yes" in grade:
                doc.metadata["relevance_grade"] = "relevant"
                relevant.append(doc)
            else:
                doc.metadata["relevance_grade"] = "irrelevant"
                irrelevant.append(doc)
        except Exception as e:
            logger.warning("Relevance grading failed for doc, retaining by default: %s", e)
            relevant.append(doc)

    return relevant, irrelevant


async def check_hallucination(
    answer: str,
    source_documents: List[Document],
) -> str:
    if not source_documents:
        return "grounded"

    docs_text = "\n\n---\n\n".join(
        [f"[Chunk {i+1}]: {doc.page_content}" for i, doc in enumerate(source_documents)]
    )

    prompt = ChatPromptTemplate.from_template(HALLUCINATION_PROMPT)
    chain = prompt | _grading_llm

    try:
        result = await chain.ainvoke({
            "documents": docs_text,
            "answer": answer,
        })
        verdict = result.content.strip().lower()
        if "hallucinated" in verdict:
            return "hallucinated"
        return "grounded"
    except Exception as e:
        logger.warning("Hallucination check failed, defaulting to grounded: %s", e)
        return "grounded"

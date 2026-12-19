"""
app/services/grading_services.py

LLM-as-judge services for Corrective RAG:
- Parallelized document relevance grading via asyncio.gather
- Structured groundedness / hallucination checking with corrective feedback
Reuses centralized LLM instances from llm_services.
"""

import asyncio
import json
import logging
import re
from typing import Any, List, Literal, Tuple

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, model_validator

from app.services.llm_services import fast_llm_deterministic

logger = logging.getLogger(__name__)

_grading_llm = fast_llm_deterministic
_DEFAULT_REGEN_INSTRUCTIONS = (
    "Remove or correct any unsupported claims using only the provided source documents; "
    "preserve accurate supported statements and explicitly state when evidence is missing."
)


class HallucinationIssue(BaseModel):
    """Structured diagnostic for a single unsupported or contradictory claim."""

    claim: str = Field(..., description="Specific unsupported or contradictory claim from the answer")
    reason: str = Field(..., description="Concise explanation of why the claim is unsupported or contradictory")
    relevant_evidence: str = Field(
        default="",
        description="Supporting excerpt or fact from the provided sources, or empty if none exists",
    )
    suggested_correction: str = Field(
        ...,
        description="Correction strictly supported by the sources, or instruction to remove/state limitation",
    )

    @model_validator(mode="after")
    def _compact_fields(self) -> "HallucinationIssue":
        self.claim = self.claim.strip()[:300]
        self.reason = self.reason.strip()[:300]
        self.relevant_evidence = self.relevant_evidence.strip()[:400]
        self.suggested_correction = self.suggested_correction.strip()[:350]
        return self


class HallucinationFeedback(BaseModel):
    """Structured groundedness verdict and regeneration guidance."""

    verdict: Literal["grounded", "hallucinated"] = Field(
        ...,
        description="'grounded' if all claims are supported by sources; 'hallucinated' otherwise",
    )
    issues: List[HallucinationIssue] = Field(
        default_factory=list,
        description="Specific unsupported or contradictory claims (empty when grounded)",
    )
    insufficient_evidence: bool = Field(
        default=False,
        description="True if provided sources lack evidence needed to verify or answer part of the question",
    )
    regeneration_instructions: str = Field(
        default="",
        description="Concise instructions for regenerating a fully grounded answer",
    )

    @model_validator(mode="after")
    def _normalize_verdict(self) -> "HallucinationFeedback":
        if self.verdict == "grounded":
            self.issues = []
            self.regeneration_instructions = ""
        else:
            self.issues = self.issues[:5]
            self.regeneration_instructions = (
                self.regeneration_instructions.strip()[:500] or _DEFAULT_REGEN_INSTRUCTIONS
            )
        return self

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

HALLUCINATION_PROMPT = """You are a rigorous hallucination evaluation judge for a RAG system.

Given the user question, source document passages, and a generated answer, verify whether every factual claim in the answer is strictly grounded in and supported by the source documents.

Rules:
- Return ONLY a valid JSON object matching this exact schema (no markdown fences or extra prose):
  {{
    "verdict": "grounded" | "hallucinated",
    "issues": [
      {{
        "claim": "<specific unsupported or contradictory claim from the answer>",
        "reason": "<concise reason why it is unsupported or contradicts the sources>",
        "relevant_evidence": "<brief supporting quote or fact from Source Documents, or empty string if none>",
        "suggested_correction": "<correction strictly supported by Source Documents, or instruction to remove/state the limitation>"
      }}
    ],
    "insufficient_evidence": true | false,
    "regeneration_instructions": "<concise 1-2 sentence instructions for fixing the answer while preserving supported parts>"
  }}
- Use "grounded" when all factual claims are supported by Source Documents (or the answer truthfully states that information is missing). In that case, set "issues": [], "insufficient_evidence": false, and "regeneration_instructions": "".
- Use "hallucinated" when any claim states facts, numbers, dates, citations, or conclusions unsupported by or contradictory to Source Documents.
- NEVER introduce external knowledge or fabricate facts in "relevant_evidence" or "suggested_correction".
- If Source Documents do not contain enough evidence for a claim, set "insufficient_evidence": true, leave "relevant_evidence": "", and in "suggested_correction" instruct to remove the unsupported claim and acknowledge that the provided documents lack that detail.
- Keep all strings concise (at most 5 issues).

User Question: {question}

Source Documents:
{documents}

Generated Answer:
{answer}

JSON Evaluation:"""


def _extract_json_dict(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("No valid JSON object found in hallucination check output")


def _parse_hallucination_feedback(raw_output: Any) -> HallucinationFeedback:
    if isinstance(raw_output, HallucinationFeedback):
        return raw_output
    if isinstance(raw_output, dict):
        if "parsed" in raw_output or "raw" in raw_output:
            parsed = raw_output.get("parsed")
            if isinstance(parsed, HallucinationFeedback):
                return parsed
            raw_msg = raw_output.get("raw")
            raw_output = getattr(raw_msg, "content", raw_msg)
        else:
            return HallucinationFeedback.model_validate(raw_output)

    text = getattr(raw_output, "content", raw_output)
    if not isinstance(text, str):
        raise ValueError(f"Unsupported hallucination judge output type: {type(raw_output).__name__}")

    try:
        payload = _extract_json_dict(text)
        return HallucinationFeedback.model_validate(payload)
    except Exception as parse_err:
        lowered = text.strip().lower()
        if "hallucinated" in lowered and "grounded" not in lowered:
            logger.warning("Structured hallucination parse fallback (%s); treating plain verdict as hallucinated.", parse_err)
            return HallucinationFeedback(
                verdict="hallucinated",
                regeneration_instructions=_DEFAULT_REGEN_INSTRUCTIONS,
            )
        if "grounded" in lowered and "hallucinated" not in lowered:
            logger.warning("Structured hallucination parse fallback (%s); treating plain verdict as grounded.", parse_err)
            return HallucinationFeedback(verdict="grounded")
        raise parse_err


async def grade_document_relevance(
    question: str,
    documents: List[Document],
) -> Tuple[List[Document], List[Document]]:
    if not documents:
        return [], []

    prompt = ChatPromptTemplate.from_template(RELEVANCE_PROMPT)
    chain = prompt | _grading_llm

    async def _grade_one(doc: Document) -> Tuple[Document, bool]:
        try:
            result = await chain.ainvoke({
                "question": question,
                "document": doc.page_content,
            })
            grade = result.content.strip().lower()
            if "yes" in grade:
                doc.metadata["relevance_grade"] = "relevant"
                return doc, True
            doc.metadata["relevance_grade"] = "irrelevant"
            return doc, False
        except Exception as e:
            logger.warning("Relevance grading failed for doc, retaining by default: %s", e)
            return doc, True

    graded_results = await asyncio.gather(*(_grade_one(doc) for doc in documents))

    relevant = [doc for doc, is_rel in graded_results if is_rel]
    irrelevant = [doc for doc, is_rel in graded_results if not is_rel]
    return relevant, irrelevant


async def check_hallucination(
    answer: str,
    source_documents: List[Document],
    question: str = "",
) -> HallucinationFeedback:
    if not source_documents:
        return HallucinationFeedback(verdict="grounded")

    docs_text = "\n\n---\n\n".join(
        [f"[Source {i+1}]: {doc.page_content}" for i, doc in enumerate(source_documents)]
    )

    prompt = ChatPromptTemplate.from_template(HALLUCINATION_PROMPT)
    judge_runnable = (
        _grading_llm.with_structured_output(
            HallucinationFeedback,
            method="json_mode",
            include_raw=True,
        )
        if isinstance(_grading_llm, ChatOpenAI)
        else _grading_llm
    )
    chain = prompt | judge_runnable

    try:
        result = await chain.ainvoke({
            "question": question or "N/A",
            "documents": docs_text,
            "answer": answer,
        })
        return _parse_hallucination_feedback(result)
    except Exception as e:
        logger.warning("Hallucination check failed, defaulting to grounded: %s", e)
        return HallucinationFeedback(verdict="grounded")

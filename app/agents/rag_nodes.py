"""
app/agents/rag_nodes.py

The 9 nodes for the Advanced Agentic Self-Reflective Corrective RAG pipeline.
Cleaned up imports, reuses centralized LLM instances, and unified error handling.
"""

import asyncio
import logging
from typing import Any, Dict

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from app.agents.state import ChatState
from app.services.citation_services import (
    build_cited_context,
    build_source_list,
    filter_cited_sources,
)
from app.services.conversation_services import contextualize_query
from app.services.grading_services import (
    HallucinationFeedback,
    check_hallucination,
    grade_document_relevance,
)
from app.services.llm_services import default_chat_llm, fast_llm_deterministic, get_search_tool
from app.services.query_services import multi_query_transform
from app.services.retrieval_services import (
    get_or_build_bm25_index,
    hybrid_search,
    rerank_documents,
)

logger = logging.getLogger(__name__)
MAX_HISTORY = 8

# Reusable LLMs and tools from centralized llm_services
_rag_generator_llm = default_chat_llm
_grading_judge_llm = fast_llm_deterministic
_search_tool = get_search_tool()


def _get_execution_mode(state: ChatState) -> str:
    mode = str(state.get("execution_mode") or "normal").strip().lower()
    return "think" if mode == "think" else "normal"


async def contextualize_query_node(state: ChatState):
    execution_mode = _get_execution_mode(state)
    original_query = ""
    for msg in reversed(state["messages"][-MAX_HISTORY:]):
        if isinstance(msg, HumanMessage):
            original_query = msg.content
            break

    if not original_query:
        return {
            "execution_mode": execution_mode,
            "original_query": "",
            "contextualized_query": "",
            "doc_relevance": None,
            "web_search_results": "",
            "hallucination_status": None,
            "hallucination_retries": 0,
            "hallucination_feedback": None,
            "previous_answer": None,
            "answer_quality": None,
            "answer_quality_retries": 0,
            "generation_attempt": 0,
            "rag_verified": False,
        }

    rewritten_query = await contextualize_query(
        query=original_query,
        messages=state["messages"][-MAX_HISTORY:],
    )

    return {
        "execution_mode": execution_mode,
        "original_query": original_query,
        "contextualized_query": rewritten_query,
        "doc_relevance": None,
        "web_search_results": "",
        "hallucination_status": None,
        "hallucination_retries": 0,
        "hallucination_feedback": None,
        "previous_answer": None,
        "answer_quality": None,
        "answer_quality_retries": 0,
        "generation_attempt": 0,
        "rag_verified": False,
    }


async def query_transform_node(state: ChatState):
    query = state.get("contextualized_query") or state.get("original_query", "")

    if not query:
        return {
            "transformed_queries": [],
            "retrieved_docs": [],
            "reranked_docs": [],
            "graded_docs": [],
            "web_search_results": "",
            "rag_sources": [],
            "candidate_sources": [],
            "hallucination_retries": 0,
            "hallucination_status": None,
            "hallucination_feedback": None,
            "previous_answer": None,
        }

    transformed = await multi_query_transform(query)
    return {
        "transformed_queries": transformed,
        "retrieved_docs": [],
        "reranked_docs": [],
        "graded_docs": [],
        "web_search_results": "",
        "rag_sources": [],
        "candidate_sources": [],
        "hallucination_retries": 0,
        "hallucination_status": None,
        "hallucination_feedback": None,
        "previous_answer": None,
    }


async def hybrid_retrieve_node(state: ChatState):
    queries = state.get("transformed_queries") or []
    conversation_id = state.get("conversation_id", "")
    doc_filter = state.get("doc_filter")

    if not queries:
        fallback = state.get("contextualized_query") or state.get("original_query", "")
        if fallback:
            queries = [fallback]

    if not queries or not conversation_id:
        return {"retrieved_docs": []}

    bm25_index, bm25_docs = None, None
    try:
        bm25_index, bm25_docs = await get_or_build_bm25_index(
            collection_name=conversation_id,
            doc_filter=doc_filter,
        )
    except Exception as e:
        logger.warning("BM25 corpus extraction error: %s. Proceeding with dense search.", e)

    results = await hybrid_search(
        queries=queries,
        collection_name=conversation_id,
        bm25_index=bm25_index,
        bm25_docs=bm25_docs,
        dense_k=6,
        sparse_k=6,
        doc_filter=doc_filter,
    )

    return {"retrieved_docs": results}


async def rerank_node(state: ChatState):
    query = state.get("contextualized_query") or state.get("original_query", "")
    docs = state.get("retrieved_docs") or []

    if not docs:
        return {"reranked_docs": []}

    reranked = await asyncio.to_thread(rerank_documents, query=query, documents=docs, top_k=5)
    return {"reranked_docs": reranked}


async def grade_documents_node(state: ChatState):
    query = state.get("contextualized_query") or state.get("original_query", "")
    docs = state.get("reranked_docs") or []

    if not docs:
        return {
            "graded_docs": [],
            "doc_relevance": "irrelevant",
        }

    relevant, _ = await grade_document_relevance(query, docs)

    if relevant:
        return {
            "graded_docs": relevant,
            "doc_relevance": "relevant",
            "web_search_results": "",
        }
    else:
        return {
            "graded_docs": [],
            "doc_relevance": "irrelevant",
        }


async def web_search_fallback_node(state: ChatState):
    query = state.get("contextualized_query") or state.get("original_query", "")
    try:
        web_results = await asyncio.to_thread(_search_tool.run, query)
        logger.info("Web search fallback obtained %d characters", len(web_results))
        return {
            "web_search_results": web_results,
            "graded_docs": [],
            "hallucination_feedback": None,
            "previous_answer": None,
        }
    except Exception as e:
        logger.warning("DuckDuckGo fallback search failed: %s", e)
        return {
            "web_search_results": "Web search fallback was unavailable.",
            "graded_docs": [],
            "hallucination_feedback": None,
            "previous_answer": None,
        }


RAG_GENERATE_PROMPT = """You are an accurate, analytical assistant. Answer the user's question based strictly on the provided context. If the context does not contain sufficient details to answer, state that clearly.

CITATION RULES (MANDATORY):
- For EVERY factual claim or insight, add an inline citation referencing the source tag.
- Format: [Source 1], [Source 2], etc. matching the numbered sources in the context.
- If multiple sources support a point, cite them together: [Source 1][Source 2].
- Do not fabricate citations or external facts not present in the context.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER (with inline citations):"""

RAG_REGENERATE_PROMPT = """You are an accurate, analytical assistant revising a previous draft that failed groundedness verification.

REVISION RULES (MANDATORY):
- Address every problem identified in the GROUNDEDNESS FEEDBACK below.
- Preserve accurate, supported information from the PREVIOUS ANSWER.
- Correct or remove every unsupported or contradictory claim using ONLY facts in the CONTEXT.
- If the CONTEXT lacks sufficient evidence for any claim or part of the question, explicitly acknowledge that limitation instead of inventing details.
- For EVERY factual claim or insight, include an inline citation matching the numbered sources in CONTEXT (e.g., [Source 1], [Source 1][Source 2]). Do not fabricate citations.

CONTEXT:
{context}

QUESTION:
{question}

PREVIOUS ANSWER (failed verification):
{previous_answer}

GROUNDEDNESS FEEDBACK:
{feedback}

REVISED ANSWER (strictly grounded with inline citations):"""


def _format_hallucination_feedback(feedback: Dict[str, Any]) -> str:
    lines: list[str] = []
    if feedback.get("insufficient_evidence"):
        lines.append(
            "Evidence Limitation: Provided sources lack sufficient details for one or more claims. "
            "Acknowledge missing information clearly instead of inventing facts."
        )

    instructions = str(feedback.get("regeneration_instructions") or "").strip()
    if instructions:
        lines.append(f"Instructions: {instructions}")

    issues = feedback.get("issues") or []
    if issues:
        lines.append("Issues to fix:")
        for idx, issue in enumerate(issues[:5], 1):
            if not isinstance(issue, dict):
                continue
            claim = str(issue.get("claim") or "").strip()
            reason = str(issue.get("reason") or "").strip()
            evidence = str(issue.get("relevant_evidence") or "").strip()
            correction = str(issue.get("suggested_correction") or "").strip()
            parts = [f"{idx}. Claim: {claim}"]
            if reason:
                parts.append(f"Reason: {reason}")
            if evidence:
                parts.append(f"Evidence: {evidence}")
            if correction:
                parts.append(f"Fix: {correction}")
            lines.append("   " + " | ".join(parts))

    return "\n".join(lines) if lines else "Remove unsupported claims and rely strictly on the provided context."


async def rag_generate_node(state: ChatState):
    execution_mode = _get_execution_mode(state)
    query = state.get("contextualized_query") or state.get("original_query", "")
    feedback = state.get("hallucination_feedback")

    if execution_mode == "normal":
        # Normal Mode bypasses grading and web fallback; ground strictly in reranked docs.
        docs_for_context = state.get("reranked_docs") or []
        web_results = ""
        is_feedback_retry = False
    else:
        docs_for_context = state.get("graded_docs") or []
        web_results = state.get("web_search_results") or ""
        is_feedback_retry = (
            state.get("hallucination_status") == "hallucinated"
            and isinstance(feedback, dict)
            and feedback.get("verdict") == "hallucinated"
        )

    if docs_for_context:
        context = build_cited_context(docs_for_context)
        sources = build_source_list(docs_for_context)
    elif web_results:
        context = f"[Web Search Results]:\n{web_results}"
        sources = [{"document": "Web Search (DuckDuckGo)", "page": "N/A", "preview": web_results[:180]}]
    else:
        context = "No relevant context available."
        sources = []

    if is_feedback_retry:
        previous_answer = state.get("previous_answer") or state.get("llm_response") or ""
        prompt = ChatPromptTemplate.from_messages([
            ("system", state.get("system_prompt", "")),
            ("human", RAG_REGENERATE_PROMPT),
        ])
        messages = prompt.format_messages(
            context=context,
            question=query,
            previous_answer=previous_answer,
            feedback=_format_hallucination_feedback(feedback),
        )
    else:
        prompt = ChatPromptTemplate.from_messages([
            ("system", state.get("system_prompt", "")),
            ("human", RAG_GENERATE_PROMPT),
        ])
        messages = prompt.format_messages(context=context, question=query)

    retries = state.get("hallucination_retries") or 0
    attempt = (state.get("generation_attempt") or 0) + 1
    try:
        res = await _rag_generator_llm.ainvoke(messages)
        # Do not append speculative drafts to checkpointed `messages`; only the
        # terminal verified answer is committed in answer_quality_node.
        return {
            "llm_response": res.content,
            "generation_attempt": attempt,
            "rag_sources": sources,
            "candidate_sources": sources,
            "hallucination_retries": retries,
            "hallucination_feedback": None,
            "previous_answer": None,
            "rag_verified": False,
        }
    except Exception as e:
        logger.exception("RAG generation failed: %s", e)
        return {
            "llm_response": "Sorry, I couldn't generate an answer from the documents right now.",
            "generation_attempt": attempt,
            "rag_sources": [],
            "candidate_sources": sources,
            "hallucination_retries": retries,
            "hallucination_feedback": None,
            "previous_answer": None,
            "rag_verified": False,
        }


def _normalize_hallucination_result(result: Any) -> HallucinationFeedback:
    if isinstance(result, HallucinationFeedback):
        return result
    if isinstance(result, dict):
        return HallucinationFeedback.model_validate(result)
    verdict = str(result or "").strip().lower()
    if "hallucinated" in verdict:
        return HallucinationFeedback(
            verdict="hallucinated",
            regeneration_instructions=(
                "Remove or correct any unsupported claims using only the provided source documents; "
                "preserve accurate supported statements."
            ),
        )
    return HallucinationFeedback(verdict="grounded")


async def hallucination_check_node(state: ChatState):
    query = state.get("contextualized_query") or state.get("original_query", "")
    answer = state.get("llm_response", "")
    graded_docs = state.get("graded_docs") or []
    retries = state.get("hallucination_retries") or 0

    if not graded_docs:
        return {
            "hallucination_status": "grounded",
            "hallucination_feedback": None,
            "previous_answer": None,
        }

    try:
        raw_result = await check_hallucination(answer, graded_docs, question=query)
    except TypeError as exc:
        if "question" not in str(exc):
            raise
        raw_result = await check_hallucination(answer, graded_docs)
    feedback = _normalize_hallucination_result(raw_result)

    if feedback.verdict == "hallucinated" and retries < 2:
        logger.warning(
            "Hallucination detected (attempt %d/2, issues=%d, insufficient_evidence=%s). Triggering feedback-driven re-generation.",
            retries + 1,
            len(feedback.issues),
            feedback.insufficient_evidence,
        )
        return {
            "hallucination_status": "hallucinated",
            "hallucination_retries": retries + 1,
            "hallucination_feedback": feedback.model_dump(),
            "previous_answer": answer,
        }
    elif feedback.verdict == "hallucinated":
        logger.warning("Hallucination check retry limit reached. Accepting answer.")
        return {
            "hallucination_status": "grounded",
            "hallucination_feedback": None,
            "previous_answer": None,
        }
    else:
        return {
            "hallucination_status": "grounded",
            "hallucination_feedback": None,
            "previous_answer": None,
        }


ANSWER_QUALITY_PROMPT = """You are an answer quality evaluator.
Given a User Question and a Generated Answer, determine whether the answer directly and meaningfully addresses the question.

Rules:
- Reply with ONLY 'sufficient' or 'insufficient'
- 'sufficient': Answer directly addresses the core question with facts/details
- 'insufficient': Answer is evasive, empty, or fails to address the question completely

Question: {question}
Answer: {answer}

Quality verdict (sufficient/insufficient):"""


async def answer_quality_node(state: ChatState):
    """
    Self-reflective node: Checks if the generated answer is sufficient.
    If insufficient, allows one retry re-entering query_transform.
    When accepted (sufficient or retry limit exhausted), filters cited sources
    and commits a single finalized AIMessage to conversation history.
    """
    query = state.get("contextualized_query") or state.get("original_query", "")
    answer = state.get("llm_response", "")
    retries = state.get("answer_quality_retries") or 0
    all_sources = state.get("rag_sources") or []

    def _finalize_accepted():
        cited_sources, candidate_sources = filter_cited_sources(answer, all_sources)
        return {
            "answer_quality": "sufficient",
            "llm_response": answer,
            "messages": [AIMessage(content=answer, additional_kwargs={"sources": cited_sources})],
            "rag_sources": cited_sources,
            "candidate_sources": candidate_sources,
            "rag_verified": True,
        }

    if retries >= 1:
        return _finalize_accepted()

    try:
        prompt = ChatPromptTemplate.from_template(ANSWER_QUALITY_PROMPT)
        chain = prompt | _grading_judge_llm
        result = await chain.ainvoke({"question": query, "answer": answer})
        verdict = result.content.strip().lower()

        if "insufficient" in verdict:
            logger.info("Answer quality graded insufficient; triggering query re-generation retry.")
            return {
                "answer_quality": "insufficient",
                "answer_quality_retries": retries + 1,
                "rag_verified": False,
            }
        return _finalize_accepted()
    except Exception as e:
        logger.warning("Answer quality check error: %s", e)
        return _finalize_accepted()


async def citation_validation_node(state: ChatState):
    """
    Lightweight Normal Mode finalizer (no LLM calls):
    Validates inline [Source N] citations against retrieved candidate sources,
    drops unverified/missing references from cited cards, and commits a single
    AIMessage with citation metadata to conversation history.
    """
    answer = state.get("llm_response") or ""
    all_sources = state.get("rag_sources") or []
    cited_sources, candidate_sources = filter_cited_sources(answer, all_sources)

    return {
        "llm_response": answer,
        "messages": [AIMessage(content=answer, additional_kwargs={"sources": cited_sources})],
        "rag_sources": cited_sources,
        "candidate_sources": candidate_sources,
        "rag_verified": False,
    }


def route_after_rerank(state: ChatState) -> str:
    if _get_execution_mode(state) == "think":
        return "grade_documents_node"
    return "rag_generate_node"


def route_after_grading(state: ChatState) -> str:
    if state.get("doc_relevance") == "irrelevant":
        return "web_search_fallback_node"
    return "rag_generate_node"


def route_after_generation(state: ChatState) -> str:
    if _get_execution_mode(state) == "think":
        return "hallucination_check_node"
    return "citation_validation_node"


def route_after_hallucination_check(state: ChatState) -> str:
    if state.get("hallucination_status") == "hallucinated":
        return "rag_generate_node"
    return "answer_quality_node"


def route_after_quality_check(state: ChatState) -> str:
    if state.get("answer_quality") == "insufficient":
        return "query_transform_node"
    return "__end__"

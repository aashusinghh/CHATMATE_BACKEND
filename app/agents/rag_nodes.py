"""
app/agents/rag_nodes.py

The 9 nodes for the Advanced Agentic Self-Reflective Corrective RAG pipeline:
1. contextualize_query_node - History-aware conversational reformulation
2. query_transform_node     - Multi-query generation & adaptive re-query
3. hybrid_retrieve_node     - Dense PGVector + Sparse BM25 retrieval
4. rerank_node              - Cross-encoder reranking
5. grade_documents_node     - LLM-as-judge relevance filtering
6. web_search_fallback_node - DuckDuckGo fallback when local docs are insufficient
7. rag_generate_node        - Cited synthesis generation with inline citations
8. hallucination_check_node - Grounding validation loop
9. answer_quality_node      - Self-reflective completeness and quality validation loop
"""

import logging
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.tools import DuckDuckGoSearchRun

from app.agents.state import ChatState
from app.services.conversation_services import contextualize_query
from app.services.query_services import multi_query_transform
from app.services.retrieval_services import (
    hybrid_search,
    rerank_documents,
    get_vector_store,
    build_bm25_index,
)
from app.services.grading_services import (
    grade_document_relevance,
    check_hallucination,
    _grading_llm,
)
from app.services.citation_services import build_cited_context, build_source_list
from app.services.llm_services import medical_llm

logger = logging.getLogger(__name__)
MAX_HISTORY = 8


async def contextualize_query_node(state: ChatState):
    original_query = ""
    for msg in reversed(state["messages"][-MAX_HISTORY:]):
        if isinstance(msg, HumanMessage):
            original_query = msg.content
            break

    if not original_query:
        return {
            "original_query": "",
            "contextualized_query": "",
        }

    rewritten_query = await contextualize_query(
        query=original_query,
        messages=state["messages"][-MAX_HISTORY:],
    )

    return {
        "original_query": original_query,
        "contextualized_query": rewritten_query,
    }


async def query_transform_node(state: ChatState):
    query = state.get("contextualized_query") or state.get("original_query", "")

    if not query:
        return {
            "transformed_queries": [],
        }

    transformed = await multi_query_transform(query)
    return {
        "transformed_queries": transformed,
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
        vector_store = get_vector_store(conversation_id)
        all_docs = vector_store.similarity_search("", k=400)
        if all_docs:
            if doc_filter:
                all_docs = [d for d in all_docs if d.metadata.get("doc_title") in doc_filter]
            if all_docs:
                bm25_index, bm25_docs = build_bm25_index(all_docs)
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

    reranked = rerank_documents(query=query, documents=docs, top_k=5)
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
        }
    else:
        return {
            "graded_docs": [],
            "doc_relevance": "irrelevant",
        }


async def web_search_fallback_node(state: ChatState):
    query = state.get("contextualized_query") or state.get("original_query", "")
    try:
        search_tool = DuckDuckGoSearchRun(region="us-en")
        web_results = search_tool.run(query)
        logger.info("Web search fallback obtained %d characters", len(web_results))
        return {
            "web_search_results": web_results,
            "graded_docs": [],
        }
    except Exception as e:
        logger.warning("DuckDuckGo fallback search failed: %s", e)
        return {
            "web_search_results": "Web search fallback was unavailable.",
            "graded_docs": [],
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


async def rag_generate_node(state: ChatState):
    query = state.get("contextualized_query") or state.get("original_query", "")
    graded_docs = state.get("graded_docs") or []
    web_results = state.get("web_search_results") or ""

    if graded_docs:
        context = build_cited_context(graded_docs)
        sources = build_source_list(graded_docs)
    elif web_results:
        context = f"[Web Search Results]:\n{web_results}"
        sources = [{"document": "Web Search (DuckDuckGo)", "page": "N/A", "preview": web_results[:180]}]
    else:
        context = "No relevant context available."
        sources = []

    prompt = ChatPromptTemplate.from_messages([
        ("system", state.get("system_prompt", "")),
        ("human", RAG_GENERATE_PROMPT),
    ])

    messages = prompt.format_messages(context=context, question=query)

    retries = state.get("hallucination_retries") or 0
    try:
        res = await medical_llm.ainvoke(messages)
        return {
            "llm_response": res.content,
            "messages": [res],
            "rag_sources": sources,
            "hallucination_retries": retries,
        }
    except Exception as e:
        logger.exception("RAG generation failed: %s", e)
        return {
            "llm_response": "Sorry, I couldn't generate an answer from the documents right now.",
            "messages": [],
            "rag_sources": sources,
            "hallucination_retries": retries,
        }


async def hallucination_check_node(state: ChatState):
    answer = state.get("llm_response", "")
    graded_docs = state.get("graded_docs") or []
    retries = state.get("hallucination_retries") or 0

    if not graded_docs:
        return {"hallucination_status": "grounded"}

    verdict = await check_hallucination(answer, graded_docs)

    if verdict == "hallucinated" and retries < 2:
        logger.warning("Hallucination detected (attempt %d/2). Triggering re-generation.", retries + 1)
        return {
            "hallucination_status": "hallucinated",
            "hallucination_retries": retries + 1,
        }
    elif verdict == "hallucinated":
        logger.warning("Hallucination check retry limit reached. Accepting answer.")
        return {"hallucination_status": "grounded"}
    else:
        return {"hallucination_status": "grounded"}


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
    """
    query = state.get("contextualized_query") or state.get("original_query", "")
    answer = state.get("llm_response", "")
    retries = state.get("answer_quality_retries") or 0

    if retries >= 1:
        return {"answer_quality": "sufficient"}

    try:
        prompt = ChatPromptTemplate.from_template(ANSWER_QUALITY_PROMPT)
        chain = prompt | _grading_llm
        result = await chain.ainvoke({"question": query, "answer": answer})
        verdict = result.content.strip().lower()

        if "insufficient" in verdict:
            logger.info("Answer quality graded insufficient; triggering query re-generation retry.")
            return {
                "answer_quality": "insufficient",
                "answer_quality_retries": retries + 1,
            }
        return {"answer_quality": "sufficient"}
    except Exception as e:
        logger.warning("Answer quality check error: %s", e)
        return {"answer_quality": "sufficient"}


def route_after_grading(state: ChatState) -> str:
    if state.get("doc_relevance") == "irrelevant":
        return "web_search_fallback_node"
    return "rag_generate_node"


def route_after_hallucination_check(state: ChatState) -> str:
    if state.get("hallucination_status") == "hallucinated":
        return "rag_generate_node"
    return "answer_quality_node"


def route_after_quality_check(state: ChatState) -> str:
    if state.get("answer_quality") == "insufficient":
        return "query_transform_node"
    return "__end__"

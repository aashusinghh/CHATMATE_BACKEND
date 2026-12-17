"""
app/services/query_services.py

Query transformation strategies for Advanced RAG.
Reuses centralized LLM instances from llm_services.
"""

import logging
from langchain_core.prompts import ChatPromptTemplate
from app.services.llm_services import fast_llm_creative

logger = logging.getLogger(__name__)

# Reusing centralized creative LLM instance
_query_llm = fast_llm_creative

MULTI_QUERY_PROMPT = """You are a helpful search assistant.
Given a user query, generate exactly 3 alternative search queries/rephrasings.
Approach the question from different perspectives or terminology to maximize retrieval coverage.

Rules:
- Return ONLY 3 queries, one per line
- Do NOT number them or include bullet points
- Do NOT provide explanations

User Query: {question}"""

HYDE_PROMPT = """You are a knowledgeable assistant. Given a question, write a short,
concise paragraph (3-4 sentences) that would be an ideal factual passage from a document
answering this question directly.

Question: {question}"""


async def multi_query_transform(query: str) -> list[str]:
    """Generate 3 rephrasings of the query + retain original query."""
    if not query:
        return []
    try:
        prompt = ChatPromptTemplate.from_template(MULTI_QUERY_PROMPT)
        chain = prompt | _query_llm
        result = await chain.ainvoke({"question": query})
        rephrasings = [
            q.strip().lstrip("0123456789.-* ")
            for q in result.content.strip().split("\n")
            if q.strip()
        ]
        return [query] + rephrasings[:3]
    except Exception as e:
        logger.warning("Multi-query transform failed, falling back to original query: %s", e)
        return [query]


async def hyde_transform(query: str) -> str:
    """Generate a hypothetical document passage for dense retrieval."""
    if not query:
        return query
    try:
        prompt = ChatPromptTemplate.from_template(HYDE_PROMPT)
        chain = prompt | _query_llm
        result = await chain.ainvoke({"question": query})
        return result.content.strip()
    except Exception as e:
        logger.warning("HyDE transform failed, using original query: %s", e)
        return query

"""
app/services/conversation_services.py

Conversational RAG: Contextualizes follow-up questions using chat history.
Reuses centralized LLM instances from llm_services.
"""

import logging
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from app.services.llm_services import fast_llm_deterministic

logger = logging.getLogger(__name__)

# Reusing centralized deterministic fast LLM
_contextualize_llm = fast_llm_deterministic

CONTEXTUALIZE_PROMPT = """Given the conversation history and a user's follow-up question, rewrite the question as a STANDALONE question that can be understood without the conversation history.

Rules:
- Replace pronouns (e.g. 'it', 'they', 'this', 'that', 'its') with the specific subject/noun being discussed
- Retain all relevant context or constraints mentioned in earlier turns
- If the question is ALREADY standalone and unambiguous, output it unchanged
- Do NOT answer the question or add pleasantries
- Return ONLY the rewritten question string

Conversation History:
{chat_history}

Follow-up Question:
{question}

Standalone Question:"""


async def contextualize_query(
    query: str,
    messages: list[BaseMessage],
    max_history_turns: int = 6,
) -> str:
    """Rewrite a follow-up question as a standalone question using chat history."""
    if not query:
        return ""

    recent_messages = messages[-(max_history_turns * 2):]
    if len(recent_messages) <= 1:
        return query

    history_parts = []
    for msg in recent_messages[:-1]:
        if isinstance(msg, HumanMessage):
            history_parts.append(f"User: {msg.content}")
        elif isinstance(msg, AIMessage):
            content = msg.content[:300] + "..." if len(msg.content) > 300 else msg.content
            history_parts.append(f"Assistant: {content}")

    if not history_parts:
        return query

    chat_history = "\n".join(history_parts)

    try:
        prompt = ChatPromptTemplate.from_template(CONTEXTUALIZE_PROMPT)
        chain = prompt | _contextualize_llm
        result = await chain.ainvoke({
            "chat_history": chat_history,
            "question": query,
        })
        rewritten = result.content.strip()
        if rewritten and len(rewritten) > 3:
            logger.info("Contextualized query: '%s' -> '%s'", query[:50], rewritten[:50])
            return rewritten
        return query
    except Exception as e:
        logger.warning("Query contextualization failed: %s. Using original query.", e)
        return query

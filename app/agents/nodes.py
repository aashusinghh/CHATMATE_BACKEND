"""
app/agents/nodes.py

Agent execution nodes for non-RAG modes (Doctor, Writer, Programmer, Search, Reason).
Cleaned of dead imports, redundant print statements, and unified error handling.
"""

import logging
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from app.agents.state import ChatState
from app.services.llm_services import (
    openai_search_llm,
    medical_llm,
    programmer_llm,
    writter_llm,
    reason_llm_a,
    reason_llm_b,
    reason_synthesizer_llm,
)

logger = logging.getLogger(__name__)
MAX_HISTORY = 8


async def generate_response(state: ChatState):
    messages = [
        SystemMessage(content=state["system_prompt"]),
        *state["messages"][-MAX_HISTORY:],
    ]
    try:
        res = await openai_search_llm.ainvoke(messages)
        return {
            "llm_response": res.content,
            "messages": [res],
        }
    except Exception:
        logger.exception("LLM invocation failed in generate_response")
        return {
            "llm_response": "Sorry, I couldn't process your request right now.",
            "messages": [],
        }


async def medical_chat_response(state: ChatState):
    messages = [
        SystemMessage(content=state["system_prompt"]),
        *state["messages"][-MAX_HISTORY:],
    ]
    try:
        res = await medical_llm.ainvoke(messages)
        return {
            "llm_response": res.content,
            "messages": [res],
        }
    except Exception:
        logger.exception("LLM invocation failed in medical_chat_response")
        return {
            "llm_response": "Sorry, I couldn't process your request right now.",
            "messages": [],
        }


async def programmer_chat_response(state: ChatState):
    messages = [
        SystemMessage(content=state["system_prompt"]),
        *state["messages"][-MAX_HISTORY:],
    ]
    try:
        res = await programmer_llm.ainvoke(messages)
        return {
            "llm_response": res.content,
            "messages": [res],
        }
    except Exception:
        logger.exception("LLM invocation failed in programmer_chat_response")
        return {
            "llm_response": "Sorry, I couldn't process your request right now.",
            "messages": [],
        }


async def writer_chat_response(state: ChatState):
    messages = [
        SystemMessage(content=state["system_prompt"]),
        *state["messages"][-MAX_HISTORY:],
    ]
    try:
        res = await writter_llm.ainvoke(messages)
        return {
            "llm_response": res.content,
            "messages": [res],
        }
    except Exception:
        logger.exception("LLM invocation failed in writer_chat_response")
        return {
            "llm_response": "Sorry, I couldn't process your request right now.",
            "messages": [],
        }


async def search_chat_response(state: ChatState):
    messages = [
        SystemMessage(content=state["system_prompt"]),
        *state["messages"][-MAX_HISTORY:],
    ]
    try:
        res = await openai_search_llm.ainvoke(messages)
        return {
            "llm_response": res.content,
            "messages": [res],
        }
    except Exception:
        logger.exception("LLM invocation failed in search_chat_response")
        return {
            "llm_response": "Sorry, I couldn't process your request right now.",
            "messages": [],
        }


def route_to_mode(state: ChatState) -> str:
    mode = state.get("mode")
    if mode == "doctor":
        return "medical_node"
    elif mode == "writer":
        return "writer_node"
    elif mode == "programmer":
        return "programmer_node"
    elif mode == "rag":
        return "rag_node"
    elif mode == "reason":
        return "reason_llm_a_node"
    else:
        return "search_node"


async def route_mode(state: ChatState):
    return state


async def reason_llm_a_node(state: ChatState):
    """First reasoning node: LLM-A answers the user question independently."""
    messages = [
        SystemMessage(content=state["system_prompt"]),
        *state["messages"][-MAX_HISTORY:],
    ]
    try:
        res = await reason_llm_a.ainvoke(messages)
        return {
            "reason_response_a": res.content,
        }
    except Exception:
        logger.exception("Reasoning LLM-A invocation failed")
        return {
            "reason_response_a": "LLM-A could not generate a response.",
        }


async def reason_llm_b_node(state: ChatState):
    """Second reasoning node: LLM-B answers the user question independently."""
    messages = [
        SystemMessage(content=state["system_prompt"]),
        *state["messages"][-MAX_HISTORY:],
    ]
    try:
        res = await reason_llm_b.ainvoke(messages)
        return {
            "reason_response_b": res.content,
        }
    except Exception:
        logger.exception("Reasoning LLM-B invocation failed")
        return {
            "reason_response_b": "LLM-B could not generate a response.",
        }


async def reason_synthesizer_node(state: ChatState):
    """Third reasoning node: synthesizer LLM reads both responses and produces a final answer."""
    user_question = ""
    for msg in reversed(state["messages"][-MAX_HISTORY:]):
        if isinstance(msg, HumanMessage):
            user_question = msg.content
            break

    synthesizer_system = (
        "You are a neutral synthesizer. Two AI models have independently answered the same question. "
        "Your task is to compare their responses, identify agreements and disagreements, and produce a single comprehensive, "
        "balanced final answer."
    )

    synthesizer_human = f"""Original Question:
{user_question}

Response from Model A:
{state.get('reason_response_a', 'N/A')}

Response from Model B:
{state.get('reason_response_b', 'N/A')}

Please synthesize the two responses into one clear, well-structured final answer using Markdown formatting."""

    synth_messages = [
        SystemMessage(content=synthesizer_system),
        HumanMessage(content=synthesizer_human),
    ]

    try:
        res = await reason_synthesizer_llm.ainvoke(synth_messages)
        ai_msg = AIMessage(content=res.content)
        return {
            "llm_response": res.content,
            "messages": [ai_msg],
        }
    except Exception:
        logger.exception("Reasoning synthesizer invocation failed")
        return {
            "llm_response": "Sorry, I couldn't synthesize the responses right now.",
            "messages": [],
        }

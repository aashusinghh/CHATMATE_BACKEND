"""
app/agents/graphs.py

Builds the top-level LangGraph StateGraph, lifecycle management, and checkpointer.
Uses centralized application settings, fast connection timeouts, and graceful fallback
to MemorySaver if the Postgres checkpointer is unreachable.
"""

import asyncio
import logging
import psycopg
from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode, tools_condition

from app.core.config import settings
from app.agents.state import ChatState
from app.agents.nodes import (
    search_chat_response,
    medical_chat_response,
    writer_chat_response,
    programmer_chat_response,
    route_mode,
    route_to_mode,
    reason_llm_a_node,
    reason_llm_b_node,
    reason_synthesizer_node,
)
from app.agents.rag_graph import build_rag_subgraph
from app.services.llm_services import search_tool

logger = logging.getLogger(__name__)

_workflow = None
_checkpointer_cm = None
_checkpointer = None


def patch_psycopg():
    """Disable prepared statements for Supabase pooler and enforce fast connect timeout."""
    original_connect = psycopg.AsyncConnection.connect

    @classmethod
    async def patched_connect(cls, conninfo="", **kwargs):
        kwargs["prepare_threshold"] = None
        kwargs.setdefault("connect_timeout", 5)
        return await original_connect(conninfo, **kwargs)

    psycopg.AsyncConnection.connect = patched_connect


patch_psycopg()


async def build_graph():
    """Build or retrieve the singleton compiled LangGraph application."""
    global _workflow, _checkpointer_cm, _checkpointer

    if _workflow is not None:
        return _workflow

    tools = [search_tool]
    tool_node = ToolNode(tools)
    rag_subgraph = build_rag_subgraph()

    graph = StateGraph(ChatState)
    graph.add_node("medical_node", medical_chat_response)
    graph.add_node("programmer_node", programmer_chat_response)
    graph.add_node("writer_node", writer_chat_response)
    graph.add_node("rag_node", rag_subgraph)
    graph.add_node("search_node", search_chat_response)
    graph.add_node("router_node", route_mode)
    graph.add_node("tools", tool_node)
    graph.add_node("reason_llm_a_node", reason_llm_a_node)
    graph.add_node("reason_llm_b_node", reason_llm_b_node)
    graph.add_node("reason_synthesizer_node", reason_synthesizer_node)

    graph.add_edge(START, "router_node")
    graph.add_conditional_edges("router_node", route_to_mode)
    graph.add_edge("medical_node", END)
    graph.add_edge("programmer_node", END)
    graph.add_edge("writer_node", END)
    graph.add_edge("rag_node", END)
    graph.add_conditional_edges("search_node", tools_condition)
    graph.add_edge("tools", "search_node")
    graph.add_edge("reason_llm_a_node", "reason_llm_b_node")
    graph.add_edge("reason_llm_b_node", "reason_synthesizer_node")
    graph.add_edge("reason_synthesizer_node", END)

    db_url = settings.POSTGRES_URL
    if db_url:
        cm = None
        try:
            cm = AsyncPostgresSaver.from_conn_string(db_url)
            checkpointer = await asyncio.wait_for(cm.__aenter__(), timeout=6.0)
            _checkpointer_cm = cm
            _checkpointer = checkpointer
            _workflow = graph.compile(checkpointer=_checkpointer)
            logger.info("Compiled LangGraph workflow with AsyncPostgresSaver.")
            return _workflow
        except Exception as e:
            logger.warning(
                "Postgres checkpointer unavailable (%s). Falling back to in-memory MemorySaver so server can start.",
                e,
            )
            if cm is not None:
                try:
                    await cm.__aexit__(None, None, None)
                except Exception:
                    pass

    _checkpointer = MemorySaver()
    _workflow = graph.compile(checkpointer=_checkpointer)
    return _workflow


async def delete_thread_checkpoints(thread_id: str) -> None:
    """Delete persisted LangGraph checkpoints for a deleted conversation thread."""
    if _checkpointer is None:
        return
    try:
        await _checkpointer.adelete_thread(thread_id)
    except Exception as e:
        logger.warning("Failed to delete checkpoints for thread %s: %s", thread_id, e)


async def close_graph():
    """Gracefully cleanup the checkpointer database connection."""
    global _checkpointer_cm, _checkpointer, _workflow
    if _checkpointer_cm is not None:
        try:
            await _checkpointer_cm.__aexit__(None, None, None)
        except Exception as e:
            logger.warning("Error closing checkpointer: %s", e)
        _checkpointer_cm = None
    _checkpointer = None
    _workflow = None

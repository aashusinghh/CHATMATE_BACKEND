"""
app/api/endpoints/chat_api.py

Chat API endpoints:
- POST /chat/generate (REST generation)
- POST /chat/stream (SSE token streaming with verified sources & stages)
- GET /conversations/{conversation_id}
- DELETE /conversations/{conversation_id}
- POST /chat/start
- GET /chat/{user_id}
- POST /chat/upload/{conversation_id} (Multi-format document ingestion)
- GET /chat/documents/{conversation_id}
Cleaned of dead imports, unified with dependency injection, and optimized async streaming.
"""

import os
import time
import uuid
import json
import logging
import asyncio
import tempfile
from collections import deque
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, HTTPException, status, UploadFile, Depends
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import HumanMessage, AIMessage
from langsmith import trace, traceable
from supabase import Client

from app.agents.graphs import build_graph, delete_thread_checkpoints
from app.core.deps import get_current_user, get_db
from app.core.exceptions import ChunkingError, EmptyDocumentContentError, IngestionError
from app.schemas.chat_schema import ChatRequest, NewChat
from app.services.chunking_services import enrich_chunk_metadata, semantic_chunk
from app.services.multimodal_services import load_document_with_stats
from app.services.retrieval_services import (
    clear_collection_cache,
    delete_collection_fast,
    get_vector_store,
    invalidate_collection_cache,
    list_indexed_documents_summary,
    rollback_upload_vectors,
    validate_and_index_documents,
)
from app.utils.prompts import PROMPTS
from app.utils.sanitization import sanitize_filename
from app.utils.welcome_message import WELCOME_MESSAGES

ALLOWED_UPLOAD_EXTENSIONS = {"pdf", "txt", "md", "csv"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024

chat_router = APIRouter()
logger = logging.getLogger(__name__)

# Bounded in-memory registry of recently deleted conversation IDs to prevent
# concurrent streaming or upload tasks from recreating orphaned state.
_DELETED_MAX = 2000
_deleted_order: deque[str] = deque()
_deleted_set: set[str] = set()


def _ingestion_trace_inputs(inputs: dict) -> dict:
    upload = inputs.get("file")
    filename = sanitize_filename(getattr(upload, "filename", None))
    file_format = filename.lower().rsplit(".", 1)[-1] if "." in filename else "unknown"
    return {"file_format": file_format}


def _ingestion_trace_outputs(output: object) -> dict:
    return {"status_code": getattr(output, "status_code", None)}


def mark_conversation_deleted(conversation_id: str) -> None:
    if conversation_id in _deleted_set:
        return
    if len(_deleted_order) >= _DELETED_MAX:
        oldest = _deleted_order.popleft()
        _deleted_set.discard(oldest)
    _deleted_order.append(conversation_id)
    _deleted_set.add(conversation_id)


def is_conversation_deleted(conversation_id: str) -> bool:
    return conversation_id in _deleted_set


async def _cleanup_conversation_resources(
    conversation_id: str,
    mode: Optional[str],
    db: Client,
) -> None:
    """
    Asynchronously clean up all secondary conversation artifacts in parallel:
    - Supabase documents registry rows
    - PGVector collection & embeddings (single cascading SQL DELETE)
    - LangGraph persisted thread checkpoints
    Retries transient failures up to 2 times.
    """
    async def _delete_doc_rows() -> None:
        await asyncio.to_thread(
            lambda: db.table("documents").delete().eq("conversation_id", conversation_id).execute()
        )

    for attempt in range(3):
        try:
            tasks = [_delete_doc_rows(), delete_thread_checkpoints(conversation_id)]
            if mode == "rag":
                tasks.append(delete_collection_fast(conversation_id))
            await asyncio.gather(*tasks)
            return
        except Exception as cleanup_err:
            if attempt == 2:
                logger.exception(
                    "Background cleanup failed after retries for conversation %s: %s",
                    conversation_id,
                    cleanup_err,
                )
            else:
                await asyncio.sleep(0.5 * (attempt + 1))


@chat_router.get("/chat/test")
def chat_test(current_user: dict = Depends(get_current_user)):
    return {"message": "Chat endpoint working!", "user": current_user.get("sub")}


@chat_router.post("/chat/generate")
async def generate_response(
    req: ChatRequest,
    current_user: dict = Depends(get_current_user),
    db: Client = Depends(get_db),
):
    if req.user_id != current_user.get("sub"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorised to send messages as another user",
        )

    try:
        user_with_convo = (
            db.table("conversations")
            .select("user_id", "conversation_id", "mode")
            .eq("user_id", req.user_id)
            .eq("conversation_id", req.conversation_id)
            .execute()
        )

        if len(user_with_convo.data) == 0:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"data": "wrong conversation id"},
            )

        initial_state = {
            "mode": req.mode,
            "execution_mode": req.execution_mode,
            "user_id": req.user_id,
            "messages": [HumanMessage(content=req.query)],
            "system_prompt": PROMPTS[req.mode],
            "llm_response": None,
            "conversation_id": req.conversation_id,
            "doc_filter": req.doc_filter,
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

        config = {
            "configurable": {"thread_id": req.conversation_id},
            "metadata": {
                "execution_mode": req.execution_mode,
                "chat_mode": req.mode,
                "conversation_id": req.conversation_id,
            },
            "tags": [req.mode, f"execution_mode:{req.execution_mode}"] if req.mode == "rag" else [req.mode],
        }
        workflow = await build_graph()
        res = await workflow.ainvoke(initial_state, config=config)
        llm_res = res.get("llm_response", "")

        return JSONResponse(status_code=status.HTTP_200_OK, content={"messages": llm_res})
    except Exception as e:
        logger.exception("Chat generation failed: %s", e)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": str(e)},
        )


@chat_router.post("/chat/stream")
async def stream_response(
    req: ChatRequest,
    current_user: dict = Depends(get_current_user),
    db: Client = Depends(get_db),
):
    """SSE endpoint that streams LLM tokens in real-time."""
    if req.user_id != current_user.get("sub"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorised to send messages as another user",
        )

    try:
        user_with_convo = await asyncio.to_thread(
            lambda: (
                db.table("conversations")
                .select("user_id", "conversation_id", "mode")
                .eq("user_id", req.user_id)
                .eq("conversation_id", req.conversation_id)
                .execute()
            )
        )

        if len(user_with_convo.data) == 0 or is_conversation_deleted(req.conversation_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="wrong conversation id",
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Database query error in stream: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )

    initial_state = {
        "mode": req.mode,
        "execution_mode": req.execution_mode,
        "user_id": req.user_id,
        "messages": [HumanMessage(content=req.query)],
        "system_prompt": PROMPTS[req.mode],
        "llm_response": None,
        "conversation_id": req.conversation_id,
        "doc_filter": req.doc_filter,
        "retrieved_docs": [],
        "reranked_docs": [],
        "graded_docs": [],
        "rag_sources": [],
        "candidate_sources": [],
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
    config = {
        "configurable": {"thread_id": req.conversation_id},
        "metadata": {
            "execution_mode": req.execution_mode,
            "chat_mode": req.mode,
            "conversation_id": req.conversation_id,
        },
        "tags": [req.mode, f"execution_mode:{req.execution_mode}"] if req.mode == "rag" else [req.mode],
    }
    request_id = str(uuid.uuid4())

    async def event_generator():
        workflow = await build_graph()
        async for frame in stream_chat_events(
            workflow=workflow,
            initial_state=initial_state,
            config=config,
            mode=req.mode,
            conversation_id=req.conversation_id,
            request_id=request_id,
            execution_mode=req.execution_mode,
        ):
            yield frame

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def stream_chat_events(
    *,
    workflow,
    initial_state: dict,
    config: dict,
    mode: str,
    conversation_id: str,
    request_id: str,
    execution_mode: str = "normal",
):
    """
    Attempt-aware SSE event generator with explicit terminal guarantees.

    Emits:
      request_started -> (stage / attempt_started / token / attempt_rejected /
      stage_complete)* -> sources (RAG) -> done | error | cancelled
    """
    normalized_execution_mode = "think" if execution_mode == "think" else "normal"
    active_attempt_tokens = ""
    accepted_answer = ""
    accepted_sources: list = []
    candidate_sources: list = []
    is_verified = False
    current_attempt = 0
    node_attempts: dict[str, int] = {}

    def _iter_final_chunks(text: str, chunk_size: int = 32):
        for i in range(0, len(text), chunk_size):
            yield text[i : i + chunk_size]

    stage_messages = {
        "contextualize_query_node": "Contextualizing question from conversation...",
        "query_transform_node": "Generating multi-query search variations...",
        "hybrid_retrieve_node": "Running dense & sparse hybrid retrieval...",
        "rerank_node": "Reranking candidates with cross-encoder...",
        "grade_documents_node": "Grading document relevance...",
        "web_search_fallback_node": "Searching web for fallback context...",
        "rag_generate_node": "Drafting cited response...",
        "citation_validation_node": "Validating citations...",
        "hallucination_check_node": "Validating groundedness & accuracy...",
        "answer_quality_node": "Evaluating response completeness...",
    }

    def _sse(event_name: str, payload: dict) -> str:
        return f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"

    yield _sse(
        "request_started",
        {
            "request_id": request_id,
            "conversation_id": conversation_id,
            "mode": mode,
            "execution_mode": normalized_execution_mode,
        },
    )

    try:
        is_reason_mode = mode == "reason"
        is_rag_mode = mode == "rag"
        is_think_rag = is_rag_mode and normalized_execution_mode == "think"

        async for event in workflow.astream_events(
            initial_state, config=config, version="v2"
        ):
            if is_conversation_deleted(conversation_id):
                logger.info("Stopping SSE stream for deleted conversation %s", conversation_id)
                yield _sse(
                    "cancelled",
                    {"request_id": request_id, "reason": "Conversation was deleted"},
                )
                return

            kind = event.get("event", "")
            metadata = event.get("metadata") or {}
            node_name = metadata.get("langgraph_node", "")
            event_name = event.get("name", "")

            if is_rag_mode and kind == "on_chain_start" and node_name in stage_messages and event_name == node_name:
                attempt_num = node_attempts.get(node_name, 0) + 1
                node_attempts[node_name] = attempt_num
                yield _sse(
                    "stage",
                    {
                        "request_id": request_id,
                        "stage": node_name,
                        "message": stage_messages[node_name],
                        "status": "retrying" if attempt_num > 1 else "running",
                        "attempt": attempt_num,
                    },
                )
                if node_name == "rag_generate_node":
                    current_attempt += 1
                    active_attempt_tokens = ""
                    if not is_think_rag:
                        yield _sse(
                            "attempt_started",
                            {"request_id": request_id, "attempt": current_attempt},
                        )

            if is_rag_mode and kind == "on_chain_end" and node_name in stage_messages and event_name == node_name:
                yield _sse(
                    "stage_complete",
                    {
                        "request_id": request_id,
                        "stage": node_name,
                        "status": "completed",
                        "attempt": node_attempts.get(node_name, 1),
                    },
                )
                output = event.get("data", {}).get("output")
                if isinstance(output, dict):
                    if node_name == "rag_generate_node":
                        if not active_attempt_tokens and isinstance(output.get("llm_response"), str):
                            active_attempt_tokens = output["llm_response"]
                    elif node_name == "citation_validation_node":
                        if isinstance(output.get("llm_response"), str):
                            accepted_answer = output["llm_response"]
                        accepted_sources = output.get("rag_sources") or []
                        candidate_sources = output.get("candidate_sources") or []
                        is_verified = bool(output.get("rag_verified", False))
                    elif node_name == "hallucination_check_node" and output.get("hallucination_status") == "hallucinated":
                        if not is_think_rag:
                            yield _sse(
                                "attempt_rejected",
                                {
                                    "request_id": request_id,
                                    "attempt": current_attempt,
                                    "reason": "groundedness_failed",
                                    "stage": node_name,
                                },
                            )
                        active_attempt_tokens = ""
                        accepted_answer = ""
                    elif node_name == "answer_quality_node":
                        if output.get("answer_quality") == "insufficient":
                            if not is_think_rag:
                                yield _sse(
                                    "attempt_rejected",
                                    {
                                        "request_id": request_id,
                                        "attempt": current_attempt,
                                        "reason": "quality_insufficient",
                                        "stage": node_name,
                                    },
                                )
                            active_attempt_tokens = ""
                            accepted_answer = ""
                        else:
                            if isinstance(output.get("llm_response"), str):
                                accepted_answer = output["llm_response"]
                            accepted_sources = output.get("rag_sources") or []
                            candidate_sources = output.get("candidate_sources") or []
                            is_verified = bool(output.get("rag_verified", True))

            if kind == "on_chat_model_stream":
                chunk = event.get("data", {}).get("chunk", None)
                if chunk and hasattr(chunk, "content") and chunk.content:
                    if is_reason_mode and node_name != "reason_synthesizer_node":
                        continue
                    if is_rag_mode and node_name != "rag_generate_node":
                        continue

                    token = chunk.content
                    active_attempt_tokens += token

                    # Think Mode buffers all intermediate drafts until CRAG verification completes.
                    if is_think_rag:
                        continue

                    if current_attempt == 0:
                        current_attempt = 1
                        yield _sse(
                            "attempt_started",
                            {"request_id": request_id, "attempt": current_attempt},
                        )

                    yield _sse(
                        "token",
                        {
                            "request_id": request_id,
                            "attempt": current_attempt,
                            "token": token,
                        },
                    )

        if is_rag_mode:
            if not accepted_answer and hasattr(workflow, "aget_state"):
                try:
                    state_snapshot = await asyncio.wait_for(workflow.aget_state(config), timeout=4.0)
                    values = getattr(state_snapshot, "values", {}) or {}
                    if is_think_rag:
                        if values.get("rag_verified") and isinstance(values.get("llm_response"), str):
                            accepted_answer = values["llm_response"]
                            is_verified = True
                    else:
                        accepted_answer = values.get("llm_response") or active_attempt_tokens
                        is_verified = bool(values.get("rag_verified", False))
                    if not accepted_sources:
                        accepted_sources = values.get("rag_sources") or []
                    if not candidate_sources:
                        candidate_sources = values.get("candidate_sources") or []
                except Exception as snap_err:
                    logger.warning("Could not read final graph state (%s): %s", request_id, snap_err)

            if is_think_rag:
                if not accepted_answer or not is_verified:
                    logger.error(
                        "Think Mode completed without a verified accepted answer (request_id=%s, verified=%s)",
                        request_id,
                        is_verified,
                    )
                    yield _sse(
                        "error",
                        {
                            "request_id": request_id,
                            "error": "Could not verify a reliable response. Please try again.",
                        },
                    )
                    return

                final_attempt = current_attempt or 1
                yield _sse(
                    "attempt_started",
                    {"request_id": request_id, "attempt": final_attempt},
                )
                for chunk in _iter_final_chunks(accepted_answer):
                    if is_conversation_deleted(conversation_id):
                        yield _sse(
                            "cancelled",
                            {"request_id": request_id, "reason": "Conversation was deleted"},
                        )
                        return
                    yield _sse(
                        "token",
                        {
                            "request_id": request_id,
                            "attempt": final_attempt,
                            "token": chunk,
                        },
                    )
                    await asyncio.sleep(0)

            yield _sse(
                "sources",
                {
                    "request_id": request_id,
                    "attempt": current_attempt or 1,
                    "sources": accepted_sources,
                    "candidates": candidate_sources,
                },
            )

        final_response = accepted_answer if is_think_rag else (accepted_answer or active_attempt_tokens)
        yield _sse(
            "done",
            {
                "request_id": request_id,
                "attempt": current_attempt or 1,
                "full_response": final_response,
                "execution_mode": normalized_execution_mode,
                "verified": is_verified if is_rag_mode else True,
            },
        )
    except asyncio.CancelledError:
        logger.info("SSE stream cancelled for request %s", request_id)
        raise
    except Exception as e:
        logger.exception("SSE stream error (request_id=%s): %s", request_id, e)
        yield _sse(
            "error",
            {
                "request_id": request_id,
                "error": "Failed to generate a response. Please try again.",
            },
        )


@chat_router.get("/chat/documents/{conversation_id}")
async def list_documents(
    conversation_id: str,
    current_user: dict = Depends(get_current_user),
    db: Client = Depends(get_db),
):
    """
    List all documents indexed for a conversation, reconciling Supabase registry
    metadata with PGVector's actual indexed collection state.
    """
    supabase_docs: list[dict] = []
    try:
        res = await asyncio.to_thread(
            lambda: (
                db.table("documents")
                .select("id, doc_title, file_size_mb, chunk_count, uploaded_at")
                .eq("conversation_id", conversation_id)
                .order("uploaded_at", desc=True)
                .execute()
            )
        )
        supabase_docs = list(res.data or [])
    except Exception as e:
        logger.warning("Could not list documents from registry table: %s", e)

    pgv_docs = await list_indexed_documents_summary(conversation_id)
    if not pgv_docs:
        return JSONResponse(status_code=status.HTTP_200_OK, content={"documents": supabase_docs})

    merged_by_title: dict[str, dict] = {}
    for row in supabase_docs:
        title = row.get("doc_title")
        if title and title not in merged_by_title:
            merged_by_title[title] = row

    for pgv_row in pgv_docs:
        title = pgv_row.get("doc_title")
        if title and title not in merged_by_title:
            merged_by_title[title] = pgv_row

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={"documents": list(merged_by_title.values())},
    )


@chat_router.get("/conversations/{conversation_id}")
async def get_conversation(
    conversation_id: str,
    current_user: dict = Depends(get_current_user),
):
    try:
        config = {"configurable": {"thread_id": conversation_id}}
        workflow = await build_graph()
        state = await workflow.aget_state(config)
        messages = state.values.get("messages", [])

        result = []
        for msg in messages:
            role = (
                "user"
                if isinstance(msg, HumanMessage)
                else "assistant"
                if isinstance(msg, AIMessage)
                else "system"
            )
            entry: dict = {"role": role, "content": msg.content}
            sources = getattr(msg, "additional_kwargs", {}).get("sources") if hasattr(msg, "additional_kwargs") else None
            if isinstance(sources, list) and sources:
                entry["sources"] = sources
            result.append(entry)
        return JSONResponse(status_code=status.HTTP_200_OK, content={"messages": result})
    except Exception as e:
        logger.exception("Failed to fetch conversation: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fetch conversation",
        )


@chat_router.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user),
    db: Client = Depends(get_db),
):
    """
    Delete a conversation immediately from the primary conversations table (with ownership validation)
    and offload heavy secondary cleanup (documents, PGVector embeddings, LangGraph checkpoints)
    to concurrent background execution.
    """
    user_id = current_user.get("sub")
    try:
        res = await asyncio.to_thread(
            lambda: (
                db.table("conversations")
                .delete()
                .eq("conversation_id", conversation_id)
                .eq("user_id", user_id)
                .execute()
            )
        )

        if len(res.data) == 0:
            existing = await asyncio.to_thread(
                lambda: (
                    db.table("conversations")
                    .select("user_id")
                    .eq("conversation_id", conversation_id)
                    .execute()
                )
            )
            if existing.data:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Not authorised to delete another user's conversation",
                )
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No conversation exists with given conversation id",
            )

        mode = res.data[0].get("mode")
        mark_conversation_deleted(str(conversation_id))
        clear_collection_cache(str(conversation_id))
        background_tasks.add_task(_cleanup_conversation_resources, str(conversation_id), mode, db)

        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={"data": res.data, "cleanup": "scheduled"},
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to delete conversation: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@chat_router.post("/chat/start")
async def create_new_chat(
    newchat: NewChat,
    current_user: dict = Depends(get_current_user),
    db: Client = Depends(get_db),
):
    if newchat.user_id != current_user.get("sub"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorised to create a chat for another user",
        )

    conversation_id = str(uuid.uuid4())
    data = {
        "conversation_id": conversation_id,
        "user_id": newchat.user_id,
        "mode": newchat.mode,
    }
    try:
        db.table("conversations").insert(data).execute()
        welcome_message = WELCOME_MESSAGES.get(
            newchat.mode,
            "Hello! How can I help you today?",
        )
        data["messages"] = [
            {
                "role": "assistant",
                "content": welcome_message,
            }
        ]
        return JSONResponse(status_code=status.HTTP_200_OK, content={"data": data})
    except Exception as e:
        logger.exception("Failed to start conversation: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to start conversation",
        )


@chat_router.get("/chat/{user_id}")
def fetch_all_conversations(
    user_id: str,
    current_user: dict = Depends(get_current_user),
    db: Client = Depends(get_db),
):
    if user_id != current_user.get("sub"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorised to access another user's conversations",
        )

    try:
        res = (
            db.table("conversations")
            .select("conversation_id, mode, created_at")
            .eq("user_id", user_id)
            .execute()
        )
        return JSONResponse(status_code=status.HTTP_200_OK, content={"data": res.data})
    except Exception as e:
        logger.exception("Failed to get conversations: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get conversations",
        )


@chat_router.post("/chat/upload/{conversation_id}")
@traceable(
    name="document_ingestion",
    run_type="chain",
    tags=["rag", "ingestion"],
    process_inputs=_ingestion_trace_inputs,
    process_outputs=_ingestion_trace_outputs,
    exceptions_to_handle=(Exception,),
)
async def create_upload_file(
    conversation_id: UUID,
    file: UploadFile,
    current_user: dict = Depends(get_current_user),
    db: Client = Depends(get_db),
):
    conv_id_str = str(conversation_id)
    if is_conversation_deleted(conv_id_str):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation no longer exists",
        )

    user_with_convo = await asyncio.to_thread(
        lambda: (
            db.table("conversations")
            .select("user_id", "conversation_id", "mode")
            .eq("conversation_id", conv_id_str)
            .execute()
        )
    )
    if len(user_with_convo.data) == 0:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": "Wrong conversation id"},
        )

    convo_owner = user_with_convo.data[0].get("user_id")
    if convo_owner != current_user.get("sub"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorised to upload to this conversation",
        )

    safe_filename = sanitize_filename(file.filename)
    ext = safe_filename.lower().rsplit(".", 1)[-1] if "." in safe_filename else ""
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file format. Upload a PDF, TXT, Markdown (.md), or CSV file.",
        )

    upload_id = str(uuid.uuid4())
    started_at = time.perf_counter()
    path = None
    extract_stats: dict = {
        "doc_title": safe_filename,
        "file_format": ext,
        "page_count": 0,
        "extracted_chars": 0,
        "nul_chars_removed": 0,
        "empty_docs_skipped": 0,
    }

    try:
        async with trace(
            "ingestion.read_and_stage_upload",
            run_type="tool",
            inputs={"file_format": ext},
            exceptions_to_handle=(Exception,),
        ) as stage_run:
            raw_bytes = await file.read()
            if not raw_bytes:
                raise EmptyDocumentContentError(f"'{safe_filename}' is empty.")

            file_size_mb = len(raw_bytes) / (1024 * 1024)
            if len(raw_bytes) > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="File size greater than 100 MB not allowed",
                )

            suffix = f".{ext}"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(raw_bytes)
                path = tmp.name
            stage_run.end(outputs={"file_size_bytes": len(raw_bytes)})

        # 1. Extract & sanitize document content/metadata
        async with trace(
            "ingestion.extract_and_sanitize",
            run_type="parser",
            inputs={"file_format": ext},
            exceptions_to_handle=(Exception,),
        ) as extract_run:
            docs, extract_stats = await load_document_with_stats(
                file_path=path, doc_title=safe_filename
            )
            extract_run.end(outputs={
                "document_count": len(docs),
                "page_count": extract_stats["page_count"],
                "page_doc_count": extract_stats.get("page_doc_count", len(docs)),
                "table_doc_count": extract_stats.get("table_doc_count", 0),
                "extracted_chars": extract_stats["extracted_chars"],
                "nul_chars_removed": extract_stats["nul_chars_removed"],
                "empty_documents_skipped": extract_stats["empty_docs_skipped"],
            })

        # 2. Semantic chunking with globally batched, length-sorted embeddings
        chunk_stats: dict = {}
        try:
            async with trace(
                "ingestion.semantic_chunking",
                run_type="chain",
                inputs={"document_count": len(docs)},
                exceptions_to_handle=(Exception,),
            ) as chunk_run:
                def _run_chunking():
                    return semantic_chunk(docs, already_sanitized=True, stats_out=chunk_stats)

                doc_chunks = await asyncio.to_thread(_run_chunking)
                chunk_run.end(outputs={
                    "chunk_count": len(doc_chunks),
                    **chunk_stats,
                })
        except Exception as chunk_exc:
            raise ChunkingError(
                f"Failed to split '{safe_filename}' into semantic chunks.",
                cause=chunk_exc,
            ) from chunk_exc

        if not doc_chunks:
            raise EmptyDocumentContentError(
                f"'{safe_filename}' yielded no usable text chunks after sanitization."
            )

        # 3. Enrich with sanitized document title, page indices, and upload_id
        async with trace(
            "ingestion.metadata_enrichment",
            run_type="chain",
            inputs={"chunk_count": len(doc_chunks), "generate_summaries": False},
            exceptions_to_handle=(Exception,),
        ) as enrichment_run:
            doc_chunks = await enrich_chunk_metadata(
                doc_chunks,
                doc_title=safe_filename,
                generate_summaries=False,
                upload_id=upload_id,
                already_sanitized=True,
            )
            enrichment_run.end(outputs={"enriched_chunk_count": len(doc_chunks)})
        if not doc_chunks:
            raise EmptyDocumentContentError(
                f"'{safe_filename}' yielded no valid non-empty chunks to index."
            )

        if is_conversation_deleted(conv_id_str):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation was deleted during upload",
            )

        # 4. Final boundary validation, length-sorted batch embedding & bulk PGVector storage
        async with trace(
            "ingestion.validate_and_index",
            run_type="chain",
            inputs={"chunk_count": len(doc_chunks)},
            exceptions_to_handle=(Exception,),
        ) as index_run:
            index_stats = await validate_and_index_documents(
                collection_name=conv_id_str,
                documents=doc_chunks,
                upload_id=upload_id,
                already_sanitized=True,
            )
            index_run.end(outputs=index_stats)

        if is_conversation_deleted(conv_id_str):
            await rollback_upload_vectors(conv_id_str, upload_id)
            await delete_collection_fast(conv_id_str)
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation was deleted during indexing",
            )

        # 5. Track in Supabase document registry table ONLY after PGVector indexing succeeds
        registry_status = "indexed"
        doc_info = {
            "id": f"pgv:{safe_filename}",
            "doc_title": safe_filename,
            "file_size_mb": round(file_size_mb, 2),
            "chunk_count": index_stats["indexed_chunks"],
            "uploaded_at": "",
        }
        try:
            async with trace(
                "ingestion.registry_insert",
                run_type="tool",
                inputs={"chunk_count": index_stats["indexed_chunks"]},
                exceptions_to_handle=(Exception,),
            ) as registry_run:
                reg_res = await asyncio.to_thread(
                    lambda: db.table("documents").insert({
                        "conversation_id": conv_id_str,
                        "doc_title": safe_filename,
                        "file_size_mb": round(file_size_mb, 2),
                        "chunk_count": index_stats["indexed_chunks"],
                    }).execute()
                )
                registry_run.end(outputs={"registered": True})
            if getattr(reg_res, "data", None) and isinstance(reg_res.data, list) and reg_res.data[0]:
                row = reg_res.data[0]
                doc_info = {
                    "id": str(row.get("id") or doc_info["id"]),
                    "doc_title": row.get("doc_title") or safe_filename,
                    "file_size_mb": float(row.get("file_size_mb") or doc_info["file_size_mb"]),
                    "chunk_count": int(row.get("chunk_count") or doc_info["chunk_count"]),
                    "uploaded_at": str(row.get("uploaded_at") or ""),
                }
        except Exception as reg_err:
            registry_status = "indexed_registry_warning"
            logger.warning(
                "Document registry insert skipped (upload_id=%s, doc_title=%s, error_type=%s): %s",
                upload_id,
                safe_filename,
                type(reg_err).__name__,
                reg_err,
            )

        duration_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        total_nuls = extract_stats["nul_chars_removed"] + index_stats["boundary_nuls_removed"]
        total_empty_skipped = extract_stats["empty_docs_skipped"] + index_stats["empty_chunks_skipped"]

        logger.info(
            "Document ingestion succeeded (upload_id=%s, conversation_id=%s, doc_title=%s, "
            "format=%s, encoding=%s, pages=%d, extracted_chars=%d, nul_chars_removed=%d, "
            "chunks=%d, empty_skipped=%d, duration_ms=%.2f)",
            upload_id,
            conv_id_str,
            safe_filename,
            extract_stats["file_format"],
            extract_stats.get("encoding", "unknown"),
            extract_stats["page_count"],
            extract_stats["extracted_chars"],
            total_nuls,
            index_stats["indexed_chunks"],
            total_empty_skipped,
            duration_ms,
        )

        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "message": "File ingested successfully",
                "upload_id": upload_id,
                "document": safe_filename,
                "chunks": index_stats["indexed_chunks"],
                "status": registry_status,
                "doc_info": doc_info,
            },
        )
    except HTTPException:
        raise
    except IngestionError as ing_err:
        duration_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        logger.warning(
            "Document ingestion failed (upload_id=%s, conversation_id=%s, doc_title=%s, "
            "format=%s, stage=%s, pages=%d, extracted_chars=%d, nul_chars_removed=%d, "
            "duration_ms=%.2f, error_type=%s, cause=%s)",
            upload_id,
            conv_id_str,
            safe_filename,
            extract_stats["file_format"],
            ing_err.stage,
            extract_stats["page_count"],
            extract_stats["extracted_chars"],
            extract_stats["nul_chars_removed"],
            duration_ms,
            type(ing_err).__name__,
            type(ing_err.cause).__name__ if ing_err.cause else "none",
        )
        raise HTTPException(
            status_code=ing_err.status_code,
            detail=ing_err.user_message,
        )
    except Exception as exc:
        duration_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        logger.exception(
            "Unexpected ingestion failure (upload_id=%s, conversation_id=%s, doc_title=%s, "
            "format=%s, duration_ms=%.2f, error_type=%s)",
            upload_id,
            conv_id_str,
            safe_filename,
            extract_stats["file_format"],
            duration_ms,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process and index the uploaded document. Please try again.",
        )
    finally:
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass

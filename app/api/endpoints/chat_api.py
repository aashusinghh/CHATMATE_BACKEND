from fastapi import APIRouter, HTTPException, status, UploadFile, Depends
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_postgres import PGVector
from uuid import UUID

from app.agents.graphs import build_graph
from app.schemas.chat_schema import ChatRequest, NewChat
from app.utils.prompts import PROMPTS
from app.utils.welcome_message import WELCOME_MESSAGES
from app.db.supabase import get_supabase
from app.core.deps import get_current_user

import logging
import uuid
import time
import tempfile
import os
import json
import asyncio


load_dotenv()

chat_router = APIRouter()
logger = logging.getLogger(__name__)


@chat_router.get("/chat/test")
def chat_test(current_user: dict = Depends(get_current_user)):
    return {"message": "Chat endpoint working!", "user": current_user.get("sub")}


@chat_router.post("/chat/generate")
async def generate_response(
    req: ChatRequest,
    current_user: dict = Depends(get_current_user),
):
    
    if req.user_id != current_user.get("sub"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorised to send messages as another user",
        )

    supabase = get_supabase()
    try:
        user_with_convo = (
            supabase.table("conversations")
            .select("user_id", "conversation_id", "mode")
            .eq("user_id", req.user_id)
            .eq("conversation_id", req.conversation_id)
            .execute()
        )

        if len(user_with_convo.data) == 0:
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"data": "wrong conversation id"},
            )

        initial_state = {
            "mode": req.mode,
            "user_id": req.user_id,
            "messages": [HumanMessage(content=req.query)],
            "system_prompt": PROMPTS[req.mode],
            "llm_response": None,
            "conversation_id": req.conversation_id,
            "doc_filter": req.doc_filter,
        }

        config1 = {"configurable": {"thread_id": req.conversation_id}}
        workflow = await build_graph()
        res = await workflow.ainvoke(initial_state, config=config1)
        llm_res = res.get("llm_response", "")

        return JSONResponse(status_code=200, content={"messages": llm_res})
    except Exception as e:
        logger.exception(e)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": str(e)},
        )


@chat_router.post("/chat/stream")
async def stream_response(
    req: ChatRequest,
    current_user: dict = Depends(get_current_user),
):
    """SSE endpoint that streams LLM tokens in real-time."""

    if req.user_id != current_user.get("sub"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorised to send messages as another user",
        )

    supabase = get_supabase()
    try:
        user_with_convo = (
            supabase.table("conversations")
            .select("user_id", "conversation_id", "mode")
            .eq("user_id", req.user_id)
            .eq("conversation_id", req.conversation_id)
            .execute()
        )

        if len(user_with_convo.data) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="wrong conversation id",
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )

    initial_state = {
        "mode": req.mode,
        "user_id": req.user_id,
        "messages": [HumanMessage(content=req.query)],
        "system_prompt": PROMPTS[req.mode],
        "llm_response": None,
        "conversation_id": req.conversation_id,
        "doc_filter": req.doc_filter,
    }
    config1 = {"configurable": {"thread_id": req.conversation_id}}

    async def event_generator():
        full_response = ""
        try:
            workflow = await build_graph()

            # Determine which nodes produce the final user-facing response.
            # For 'reason' mode, only stream from the synthesizer node.
            # For all other modes, stream from any chat model event.
            is_reason_mode = req.mode == "reason"

            async for event in workflow.astream_events(
                initial_state, config=config1, version="v2"
            ):
                kind = event.get("event", "")

                if req.mode == "rag":
                    node_name = event.get("metadata", {}).get("langgraph_node", "")
                    stage_messages = {
                        "contextualize_query_node": "Contextualizing question from conversation...",
                        "query_transform_node": "Generating multi-query search variations...",
                        "hybrid_retrieve_node": "Running dense & sparse hybrid retrieval...",
                        "rerank_node": "Reranking candidates with cross-encoder...",
                        "grade_documents_node": "Grading document relevance...",
                        "rag_generate_node": "Synthesizing answer with verified citations...",
                        "hallucination_check_node": "Validating groundedness & accuracy...",
                        "answer_quality_node": "Evaluating response completeness...",
                    }
                    if node_name in stage_messages:
                        sse_stage = json.dumps({"stage": node_name, "message": stage_messages[node_name]})
                        yield f"event: stage\ndata: {sse_stage}\n\n"

                if kind == "on_chat_model_stream":
                    chunk = event.get("data", {}).get("chunk", None)
                    if chunk and hasattr(chunk, "content") and chunk.content:
                        node_name = event.get("metadata", {}).get(
                            "langgraph_node", ""
                        )
                        # For reason mode, only stream synthesizer tokens
                        if is_reason_mode and node_name != "reason_synthesizer_node":
                            continue

                        # For rag mode, only stream from final synthesis node
                        if req.mode == "rag" and node_name != "rag_generate_node":
                            continue

                        token = chunk.content
                        full_response += token
                        sse_data = json.dumps({"token": token})
                        yield f"event: token\ndata: {sse_data}\n\n"

            # In RAG mode, extract and send sources event before done
            if req.mode == "rag":
                try:
                    state_snapshot = await workflow.aget_state(config1)
                    sources = state_snapshot.values.get("rag_sources") or []
                    if sources:
                        sse_sources = json.dumps({"sources": sources})
                        yield f"event: sources\ndata: {sse_sources}\n\n"
                except Exception as src_err:
                    logger.warning("Could not extract sources for SSE event: %s", src_err)

            # Send completion event
            sse_done = json.dumps({"full_response": full_response})
            yield f"event: done\ndata: {sse_done}\n\n"

            # Persist to checkpointer asynchronously in the background so the
            # HTTP/SSE response stream finishes immediately without blocking the client.
            async def persist_checkpointer():
                try:
                    await workflow.ainvoke(initial_state, config=config1)
                except Exception as persist_err:
                    logger.warning(
                        "Checkpointer persistence after stream failed: %s",
                        persist_err,
                    )

            asyncio.create_task(persist_checkpointer())

        except Exception as e:
            logger.exception("SSE stream error")
            sse_err = json.dumps({"error": str(e)})
            yield f"event: error\ndata: {sse_err}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

@chat_router.get("/chat/documents/{conversation_id}")
async def list_documents(
    conversation_id: str,
    current_user: dict = Depends(get_current_user),
):
    """List all documents uploaded to a conversation."""
    supabase = get_supabase()
    if not supabase:
        return JSONResponse(status_code=200, content={"documents": []})
    try:
        res = (
            supabase.table("documents")
            .select("id, doc_title, file_size_mb, chunk_count, uploaded_at")
            .eq("conversation_id", conversation_id)
            .execute()
        )
        return JSONResponse(status_code=200, content={"documents": res.data or []})
    except Exception as e:
        logger.warning("Could not list documents from registry table: %s", e)
        return JSONResponse(status_code=200, content={"documents": []})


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
            result.append({"role": role, "content": msg.content})
        return JSONResponse(status_code=200, content={"messages": result})

    except Exception as e:
        logger.exception(e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fetch conversation",
        )


@chat_router.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    current_user: dict = Depends(get_current_user),
):
    try:
        supabase = get_supabase()
        res = (
            supabase.table("conversations")
            .delete()
            .eq("conversation_id", conversation_id)
            .execute()
        )

        if len(res.data) == 0:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="No conversation exist with given conversation id",
            )

        from app.services.retrieval_services import get_vector_store
        vector_store = get_vector_store(collection_name=str(conversation_id))
        vector_store.delete_collection()

        return JSONResponse(status_code=200, content={"data": res.data})
    except Exception as e:
        logger.exception(e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@chat_router.post("/chat/start")
async def create_new_chat(
    newchat: NewChat,
    current_user: dict = Depends(get_current_user),
):
    
    if newchat.user_id != current_user.get("sub"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorised to create a chat for another user",
        )

    conversation_id = str(uuid.uuid4())
    supabase = get_supabase()
    if not supabase:
        raise HTTPException(status_code=503, detail="Database not connected")
    data = {
        "conversation_id": conversation_id,
        "user_id": newchat.user_id,
        "mode": newchat.mode,
    }
    try:
        supabase.table("conversations").insert(data).execute()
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
        return JSONResponse(status_code=200, content={"data": data})
    except Exception as e:
        logger.exception(e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to start conversation",
        )


@chat_router.get("/chat/{user_id}")
def fetch_all_conversations(
    user_id: str,
    current_user: dict = Depends(get_current_user),
):
   
    if user_id != current_user.get("sub"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorised to access another user's conversations",
        )

    supabase = get_supabase()
    if not supabase:
        return None
    try:
        res = (
            supabase.table("conversations")
            .select("conversation_id, mode, created_at")
            .eq("user_id", user_id)
            .execute()
        )
        return JSONResponse(status_code=200, content={"data": res.data})
    except Exception as e:
        logger.exception(e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get conversations",
        )


@chat_router.post("/chat/upload/{conversation_id}")
async def create_upload_file(
    conversation_id: UUID,
    file: UploadFile,
    current_user: dict = Depends(get_current_user),
):
    supabase = get_supabase()
    user_with_convo = (
        supabase.table("conversations")
        .select("user_id", "conversation_id", "mode")
        .eq("conversation_id", conversation_id)
        .execute()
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

    try:
        suffix = "." + file.filename.rsplit(".", 1)[-1] if "." in file.filename else ".tmp"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            path = tmp.name

        file_size = os.stat(path=path)
        file_size_mb = file_size.st_size / (1024 * 1024)
        if file_size_mb > 100:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File size greater than 100 MB not allowed",
            )

        from app.services.multimodal_services import load_any_document
        docs = await load_any_document(file_path=path, doc_title=file.filename)

        from app.services.chunking_services import semantic_chunk, enrich_chunk_metadata
        from app.services.retrieval_services import get_vector_store

        # 1. Semantic chunking with cosine similarity boundaries
        doc_chunks = semantic_chunk(docs)

        # 2. Enrich with document title, page indices and summaries
        doc_chunks = await enrich_chunk_metadata(
            doc_chunks,
            doc_title=file.filename,
            generate_summaries=False,
        )

        vector_store = get_vector_store(collection_name=str(conversation_id))
        vector_store.add_documents(documents=doc_chunks)

        # 3. Track in Supabase document registry table if available
        try:
            supabase.table("documents").insert({
                "conversation_id": str(conversation_id),
                "doc_title": file.filename,
                "file_size_mb": round(file_size_mb, 2),
                "chunk_count": len(doc_chunks),
            }).execute()
        except Exception as reg_err:
            logger.info("Document registry insert skipped: %s", reg_err)

        return JSONResponse(
            status_code=200,
            content={
                "message": "File ingested successfully",
                "document": file.filename,
                "chunks": len(doc_chunks),
            },
        )
    except Exception as e:
        logger.exception("Problem in ingesting File")
        logger.exception(e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Problem in ingesting File",
        )

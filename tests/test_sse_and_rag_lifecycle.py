"""
Regression tests for ChatMate's SSE lifecycle, Attempt-Aware RAG streaming,
Self-Reflective LangGraph retry loops, duplicate-response prevention,
citation filtering, and document list synchronization.
"""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver

from app.agents.rag_graph import build_rag_subgraph
from app.api.endpoints.chat_api import (
    get_conversation,
    list_documents,
    mark_conversation_deleted,
    stream_chat_events,
)
from app.services.citation_services import build_source_list, filter_cited_sources


def _parse_sse_frames(frames: list[str]) -> list[tuple[str, dict]]:
    parsed: list[tuple[str, dict]] = []
    for raw in frames:
        event_type = "message"
        data_lines: list[str] = []
        for line in raw.strip().splitlines():
            if line.startswith("event:"):
                event_type = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            parsed.append((event_type, json.loads("\n".join(data_lines))))
    return parsed


def _make_initial_rag_state(query: str, conv_id: str = "conv-test") -> dict:
    return {
        "mode": "rag",
        "user_id": "user-1",
        "messages": [HumanMessage(content=query)],
        "system_prompt": "Be concise and accurate.",
        "llm_response": None,
        "conversation_id": conv_id,
        "doc_filter": None,
        "retrieved_docs": [],
        "reranked_docs": [],
        "graded_docs": [],
        "rag_sources": [],
        "candidate_sources": [],
        "doc_relevance": None,
        "web_search_results": "",
        "hallucination_status": None,
        "hallucination_retries": 0,
        "answer_quality": None,
        "answer_quality_retries": 0,
        "generation_attempt": 0,
        "rag_verified": False,
    }


class TestCitationFiltering(unittest.TestCase):
    def test_not_found_answer_suppresses_cited_cards_and_preserves_candidates(self):
        docs = [
            Document(page_content="Chunk one about dosage.", metadata={"doc_title": "guide.pdf", "page": 2, "rerank_score": -1.4}),
            Document(page_content="Chunk two about storage.", metadata={"doc_title": "guide.pdf", "page": 5, "rerank_score": -2.1}),
        ]
        all_sources = build_source_list(docs)
        cited, candidates = filter_cited_sources(
            "The requested information could not be found in the provided documents.",
            all_sources,
        )
        self.assertEqual(cited, [])
        self.assertEqual(len(candidates), 2)

    def test_duplicate_page_sources_retain_all_citation_indices(self):
        docs = [
            Document(page_content="First excerpt on p1.", metadata={"doc_title": "a.pdf", "page": 1}),
            Document(page_content="Second excerpt on p1.", metadata={"doc_title": "a.pdf", "page": 1}),
            Document(page_content="Third excerpt on p3.", metadata={"doc_title": "a.pdf", "page": 3}),
        ]
        all_sources = build_source_list(docs)
        cited, candidates = filter_cited_sources("Supported by [Source 2] only.", all_sources)
        self.assertEqual(len(cited), 1)
        self.assertEqual(cited[0]["citation_index"], 2)
        self.assertEqual(cited[0]["page"], 1)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["page"], 3)


class TestRagSubgraphRetriesAndPersistence(unittest.IsolatedAsyncioTestCase):
    async def test_hallucination_and_quality_retries_persist_only_final_answer(self):
        doc = Document(page_content="Metformin lowers hepatic glucose output.", metadata={"doc_title": "med.pdf", "page": 4, "rerank_score": 2.5})

        gen_calls = 0

        async def fake_gen_ainvoke(messages):
            nonlocal gen_calls
            gen_calls += 1
            if gen_calls == 1:
                return AIMessage(content="Attempt 1 hallucinated claim.")
            if gen_calls == 2:
                return AIMessage(content="Attempt 2 incomplete summary.")
            return AIMessage(content="Metformin lowers hepatic glucose output [Source 1].")

        hall_calls = 0

        async def fake_hallucination(answer, docs):
            nonlocal hall_calls
            hall_calls += 1
            return "hallucinated" if hall_calls == 1 else "grounded"

        qual_calls = 0

        async def fake_quality_ainvoke(inputs):
            nonlocal qual_calls
            qual_calls += 1
            # First time through answer_quality_node -> insufficient; triggers query_transform loop
            return AIMessage(content="insufficient" if qual_calls == 1 else "sufficient")

        mock_gen_llm = MagicMock()
        mock_gen_llm.ainvoke = AsyncMock(side_effect=fake_gen_ainvoke)

        mock_judge_llm = RunnableLambda(fake_quality_ainvoke)

        subgraph = build_rag_subgraph()
        # Compile standalone with MemorySaver to inspect checkpointed history across turns
        from langgraph.graph import START, END, StateGraph
        from app.agents.state import ChatState

        parent = StateGraph(ChatState)
        parent.add_node("rag", subgraph)
        parent.add_edge(START, "rag")
        parent.add_edge("rag", END)
        checkpointer = MemorySaver()
        app_graph = parent.compile(checkpointer=checkpointer)

        with (
            patch("app.agents.rag_nodes.contextualize_query", AsyncMock(return_value="How does Metformin work?")),
            patch("app.agents.rag_nodes.multi_query_transform", AsyncMock(return_value=["How does Metformin work?"])),
            patch("app.agents.rag_nodes.get_or_build_bm25_index", AsyncMock(return_value=(None, []))),
            patch("app.agents.rag_nodes.hybrid_search", AsyncMock(return_value=[doc])),
            patch("app.agents.rag_nodes.rerank_documents", return_value=[doc]),
            patch("app.agents.rag_nodes.grade_document_relevance", AsyncMock(return_value=([doc], []))),
            patch("app.agents.rag_nodes.check_hallucination", AsyncMock(side_effect=fake_hallucination)),
            patch("app.agents.rag_nodes._rag_generator_llm", mock_gen_llm),
            patch("app.agents.rag_nodes._grading_judge_llm", mock_judge_llm),
        ):
            config = {"configurable": {"thread_id": "thread-retry-1"}}
            result = await app_graph.ainvoke(_make_initial_rag_state("How does Metformin work?", "thread-retry-1"), config=config)

            self.assertEqual(gen_calls, 3)
            self.assertEqual(result["llm_response"], "Metformin lowers hepatic glucose output [Source 1].")
            self.assertTrue(result["rag_verified"])
            ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
            self.assertEqual(len(ai_messages), 1)
            self.assertEqual(ai_messages[0].content, "Metformin lowers hepatic glucose output [Source 1].")
            self.assertEqual(len(ai_messages[0].additional_kwargs.get("sources", [])), 1)

            # Turn 2 with reset turn state must also work independently and yield 2 total AI messages
            result_turn2 = await app_graph.ainvoke(_make_initial_rag_state("Summarize again", "thread-retry-1"), config=config)
            ai_messages_t2 = [m for m in result_turn2["messages"] if isinstance(m, AIMessage)]
            self.assertEqual(len(ai_messages_t2), 2)

    async def test_web_search_fallback_branch_when_no_relevant_docs(self):
        mock_gen_llm = MagicMock()
        mock_gen_llm.ainvoke = AsyncMock(return_value=AIMessage(content="Web fallback answer."))
        mock_judge_llm = RunnableLambda(lambda _: AIMessage(content="sufficient"))
        mock_search_tool = MagicMock()
        mock_search_tool.run.return_value = "External web result text."

        app_graph = build_rag_subgraph()
        with (
            patch("app.agents.rag_nodes.contextualize_query", AsyncMock(return_value="External question")),
            patch("app.agents.rag_nodes.multi_query_transform", AsyncMock(return_value=["External question"])),
            patch("app.agents.rag_nodes.get_or_build_bm25_index", AsyncMock(return_value=(None, []))),
            patch("app.agents.rag_nodes.hybrid_search", AsyncMock(return_value=[])),
            patch("app.agents.rag_nodes._search_tool", mock_search_tool),
            patch("app.agents.rag_nodes._rag_generator_llm", mock_gen_llm),
            patch("app.agents.rag_nodes._grading_judge_llm", mock_judge_llm),
        ):
            result = await app_graph.ainvoke(_make_initial_rag_state("External question"))

        self.assertEqual(result["llm_response"], "Web fallback answer.")
        self.assertTrue(result["rag_verified"])
        self.assertEqual(result["rag_sources"][0]["document"], "Web Search (DuckDuckGo)")


class TestSSEEventLifecycle(unittest.IsolatedAsyncioTestCase):
    async def test_sse_attempt_aware_regeneration_replaces_rejected_tokens(self):
        fake_events = [
            # Inner chain noise sharing langgraph_node metadata must NOT emit duplicate stage events
            {"event": "on_chain_start", "name": "rag_generate_node", "metadata": {"langgraph_node": "rag_generate_node"}, "data": {}},
            {"event": "on_chain_start", "name": "ChatPromptTemplate", "metadata": {"langgraph_node": "rag_generate_node"}, "data": {}},
            {"event": "on_chat_model_stream", "name": "ChatOpenAI", "metadata": {"langgraph_node": "rag_generate_node"}, "data": {"chunk": SimpleNamespace(content="Wrong ")}},
            {"event": "on_chat_model_stream", "name": "ChatOpenAI", "metadata": {"langgraph_node": "rag_generate_node"}, "data": {"chunk": SimpleNamespace(content="draft.")}},
            {"event": "on_chain_end", "name": "rag_generate_node", "metadata": {"langgraph_node": "rag_generate_node"}, "data": {"output": {"llm_response": "Wrong draft."}}},
            {"event": "on_chain_start", "name": "hallucination_check_node", "metadata": {"langgraph_node": "hallucination_check_node"}, "data": {}},
            {"event": "on_chain_end", "name": "hallucination_check_node", "metadata": {"langgraph_node": "hallucination_check_node"}, "data": {"output": {"hallucination_status": "hallucinated"}}},
            # Attempt 2 regeneration
            {"event": "on_chain_start", "name": "rag_generate_node", "metadata": {"langgraph_node": "rag_generate_node"}, "data": {}},
            {"event": "on_chat_model_stream", "name": "ChatOpenAI", "metadata": {"langgraph_node": "rag_generate_node"}, "data": {"chunk": SimpleNamespace(content="Accepted ")}},
            {"event": "on_chat_model_stream", "name": "ChatOpenAI", "metadata": {"langgraph_node": "rag_generate_node"}, "data": {"chunk": SimpleNamespace(content="answer [Source 1].")}},
            {"event": "on_chain_end", "name": "rag_generate_node", "metadata": {"langgraph_node": "rag_generate_node"}, "data": {"output": {"llm_response": "Accepted answer [Source 1]."}}},
            {"event": "on_chain_start", "name": "hallucination_check_node", "metadata": {"langgraph_node": "hallucination_check_node"}, "data": {}},
            {"event": "on_chain_end", "name": "hallucination_check_node", "metadata": {"langgraph_node": "hallucination_check_node"}, "data": {"output": {"hallucination_status": "grounded"}}},
            {"event": "on_chain_start", "name": "answer_quality_node", "metadata": {"langgraph_node": "answer_quality_node"}, "data": {}},
            {
                "event": "on_chain_end",
                "name": "answer_quality_node",
                "metadata": {"langgraph_node": "answer_quality_node"},
                "data": {
                    "output": {
                        "answer_quality": "sufficient",
                        "llm_response": "Accepted answer [Source 1].",
                        "rag_sources": [{"citation_index": 1, "document": "doc.pdf", "page": 2, "preview": "Proof"}],
                        "candidate_sources": [],
                    }
                },
            },
        ]

        class _FakeWorkflow:
            async def astream_events(self, initial_state, config=None, version="v2"):
                for ev in fake_events:
                    yield ev

        frames: list[str] = []
        async for f in stream_chat_events(
            workflow=_FakeWorkflow(),
            initial_state=_make_initial_rag_state("q"),
            config={"configurable": {"thread_id": "c1"}},
            mode="rag",
            conversation_id="c1",
            request_id="req-123",
        ):
            frames.append(f)

        events = _parse_sse_frames(frames)
        names = [e[0] for e in events]
        self.assertEqual(names[0], "request_started")
        self.assertEqual(names[-1], "done")
        self.assertEqual(names.count("attempt_started"), 2)
        self.assertEqual(names.count("attempt_rejected"), 1)
        # Only 2 rag_generate_node stage starts (inner ChatPromptTemplate ignored)
        rag_gen_stages = [d for t, d in events if t == "stage" and d.get("stage") == "rag_generate_node"]
        self.assertEqual(len(rag_gen_stages), 2)
        self.assertEqual(rag_gen_stages[1]["status"], "retrying")
        self.assertEqual(rag_gen_stages[1]["attempt"], 2)

        done_payload = events[-1][1]
        self.assertEqual(done_payload["request_id"], "req-123")
        self.assertEqual(done_payload["attempt"], 2)
        self.assertEqual(done_payload["full_response"], "Accepted answer [Source 1].")
        self.assertNotIn("Wrong", done_payload["full_response"])

    async def test_sse_error_never_emits_done(self):
        class _FailingWorkflow:
            async def astream_events(self, initial_state, config=None, version="v2"):
                yield {"event": "on_chain_start", "name": "contextualize_query_node", "metadata": {"langgraph_node": "contextualize_query_node"}, "data": {}}
                raise RuntimeError("Upstream LLM timeout")

        frames: list[str] = []
        async for f in stream_chat_events(
            workflow=_FailingWorkflow(),
            initial_state=_make_initial_rag_state("q"),
            config={"configurable": {"thread_id": "c-err"}},
            mode="rag",
            conversation_id="c-err",
            request_id="req-err",
        ):
            frames.append(f)

        events = _parse_sse_frames(frames)
        names = [e[0] for e in events]
        self.assertIn("error", names)
        self.assertNotIn("done", names)

    async def test_sse_deleted_conversation_emits_cancelled(self):
        conv_id = "conv-deleted-mid-stream"

        class _SlowWorkflow:
            async def astream_events(self, initial_state, config=None, version="v2"):
                mark_conversation_deleted(conv_id)
                yield {"event": "on_chain_start", "name": "contextualize_query_node", "metadata": {"langgraph_node": "contextualize_query_node"}, "data": {}}

        frames: list[str] = []
        async for f in stream_chat_events(
            workflow=_SlowWorkflow(),
            initial_state=_make_initial_rag_state("q", conv_id),
            config={"configurable": {"thread_id": conv_id}},
            mode="rag",
            conversation_id=conv_id,
            request_id="req-del",
        ):
            frames.append(f)

        events = _parse_sse_frames(frames)
        names = [e[0] for e in events]
        self.assertEqual(names[-1], "cancelled")
        self.assertNotIn("done", names)


class TestDocumentSyncAndHistoryCitations(unittest.IsolatedAsyncioTestCase):
    async def test_list_documents_reconciles_pgvector_when_supabase_empty(self):
        mock_db = MagicMock()
        mock_db.table.return_value.select.return_value.eq.return_value.order.return_value.execute.return_value = SimpleNamespace(data=[])

        pgv_summary = [
            {
                "id": "pgv:handbook.pdf",
                "doc_title": "handbook.pdf",
                "file_size_mb": 0.0,
                "chunk_count": 14,
                "uploaded_at": "",
            }
        ]
        with patch("app.api.endpoints.chat_api.list_indexed_documents_summary", AsyncMock(return_value=pgv_summary)):
            resp = await list_documents("conv-sync-1", current_user={"sub": "u1"}, db=mock_db)

        body = json.loads(resp.body.decode("utf-8"))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(body["documents"]), 1)
        self.assertEqual(body["documents"][0]["doc_title"], "handbook.pdf")
        self.assertEqual(body["documents"][0]["chunk_count"], 14)

    async def test_get_conversation_preserves_historical_message_sources(self):
        saved_sources = [{"citation_index": 1, "document": "deleted_doc.pdf", "page": 3, "preview": "Quote"}]
        fake_state = SimpleNamespace(
            values={
                "messages": [
                    HumanMessage(content="Question?"),
                    AIMessage(content="Answer [Source 1].", additional_kwargs={"sources": saved_sources}),
                ]
            }
        )
        fake_workflow = MagicMock()
        fake_workflow.aget_state = AsyncMock(return_value=fake_state)

        with patch("app.api.endpoints.chat_api.build_graph", AsyncMock(return_value=fake_workflow)):
            resp = await get_conversation("conv-hist-1", current_user={"sub": "u1"})

        body = json.loads(resp.body.decode("utf-8"))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(body["messages"]), 2)
        self.assertEqual(body["messages"][1]["sources"], saved_sources)


if __name__ == "__main__":
    unittest.main()

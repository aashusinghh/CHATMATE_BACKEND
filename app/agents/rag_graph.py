"""
app/agents/rag_graph.py

Builds the shared RAG subgraph supporting both:
- Normal Mode (default, lightweight): contextualize -> query_transform -> hybrid_retrieve -> rerank -> rag_generate -> citation_validation -> END
- Think Mode (full CRAG): includes document grading, conditional web search fallback, hallucination detection, regeneration loops, and answer quality evaluation.
"""

from langgraph.graph import START, END, StateGraph
from app.agents.state import ChatState
from app.agents.rag_nodes import (
    contextualize_query_node,
    query_transform_node,
    hybrid_retrieve_node,
    rerank_node,
    grade_documents_node,
    web_search_fallback_node,
    rag_generate_node,
    citation_validation_node,
    hallucination_check_node,
    answer_quality_node,
    route_after_rerank,
    route_after_grading,
    route_after_generation,
    route_after_hallucination_check,
    route_after_quality_check,
)


def build_rag_subgraph():
    """
    Shared RAG Subgraph architecture:

    START -> contextualize_query -> query_transform <-------------------+
                                         |                              |
                                         v                              |
                                  hybrid_retrieve                       |
                                         |                              |
                                         v                              |
                                      rerank                            |
                                   /          \\                         |
                        (normal)  /            \\ (think)                |
                                 |              v                       |
                                 |       grade_documents                |
                                 |        /           \\                 |
                                 | (rel) /             \\ (irrel)        |
                                 v      v               v               |
                               rag_generate <-- web_search_fallback     |
                                 /      |                               |
                      (normal)  /       | (think)                       |
                               v        v                               |
                   citation_validation  hallucination_check             |
                               |         | (hallucinated -> rag_gen)    |
                               v         v (grounded)                   |
                              END   answer_quality_node                 |
                                         | (insufficient) --------------+
                                         v (sufficient)
                                        END
    """
    rag_graph = StateGraph(ChatState)

    rag_graph.add_node("contextualize_query_node", contextualize_query_node)
    rag_graph.add_node("query_transform_node", query_transform_node)
    rag_graph.add_node("hybrid_retrieve_node", hybrid_retrieve_node)
    rag_graph.add_node("rerank_node", rerank_node)
    rag_graph.add_node("grade_documents_node", grade_documents_node)
    rag_graph.add_node("web_search_fallback_node", web_search_fallback_node)
    rag_graph.add_node("rag_generate_node", rag_generate_node)
    rag_graph.add_node("citation_validation_node", citation_validation_node)
    rag_graph.add_node("hallucination_check_node", hallucination_check_node)
    rag_graph.add_node("answer_quality_node", answer_quality_node)

    rag_graph.add_edge(START, "contextualize_query_node")
    rag_graph.add_edge("contextualize_query_node", "query_transform_node")
    rag_graph.add_edge("query_transform_node", "hybrid_retrieve_node")
    rag_graph.add_edge("hybrid_retrieve_node", "rerank_node")

    rag_graph.add_conditional_edges(
        "rerank_node",
        route_after_rerank,
        {
            "grade_documents_node": "grade_documents_node",
            "rag_generate_node": "rag_generate_node",
        },
    )

    rag_graph.add_conditional_edges(
        "grade_documents_node",
        route_after_grading,
        {
            "rag_generate_node": "rag_generate_node",
            "web_search_fallback_node": "web_search_fallback_node",
        },
    )

    rag_graph.add_edge("web_search_fallback_node", "rag_generate_node")

    rag_graph.add_conditional_edges(
        "rag_generate_node",
        route_after_generation,
        {
            "citation_validation_node": "citation_validation_node",
            "hallucination_check_node": "hallucination_check_node",
        },
    )

    rag_graph.add_edge("citation_validation_node", END)

    rag_graph.add_conditional_edges(
        "hallucination_check_node",
        route_after_hallucination_check,
        {
            "rag_generate_node": "rag_generate_node",
            "answer_quality_node": "answer_quality_node",
        },
    )

    rag_graph.add_conditional_edges(
        "answer_quality_node",
        route_after_quality_check,
        {
            "__end__": END,
            "query_transform_node": "query_transform_node",
        },
    )

    return rag_graph.compile()

from typing_extensions import Annotated, TypedDict
from typing import List, Optional, Dict, Any
from langchain_core.messages import HumanMessage, BaseMessage
from langchain_core.documents import Document
from langgraph.graph.message import add_messages
import operator

class QueryState(TypedDict):
    messages: Annotated[List[str], operator.add]
    
    
class ChatState(TypedDict):
    # Core existing fields
    user_id: str
    mode: str 
    messages: Annotated[list[BaseMessage], add_messages]
    system_prompt: str
    llm_response: Optional[str]
    conversation_id: Optional[str]
    reason_response_a: Optional[str]
    reason_response_b: Optional[str]

    # Advanced RAG Pipeline fields (Phase 1, 2, 3)
    execution_mode: Optional[str]
    original_query: Optional[str]
    contextualized_query: Optional[str]
    transformed_queries: Optional[list[str]]
    doc_filter: Optional[list[str]]
    retrieved_docs: Optional[list[Document]]
    reranked_docs: Optional[list[Document]]
    graded_docs: Optional[list[Document]]
    rag_sources: Optional[list[Dict[str, Any]]]
    candidate_sources: Optional[list[Dict[str, Any]]]
    doc_relevance: Optional[str]
    web_search_results: Optional[str]
    hallucination_status: Optional[str]
    hallucination_retries: Optional[int]
    hallucination_feedback: Optional[Dict[str, Any]]
    previous_answer: Optional[str]
    answer_quality: Optional[str]
    answer_quality_retries: Optional[int]
    generation_attempt: Optional[int]
    rag_verified: Optional[bool]

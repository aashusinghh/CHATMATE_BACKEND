from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    query: str = Field(..., description="Query send by user", examples=["Who are you?"])
    user_id:str = Field(..., description="User id", examples=["user1"])
    mode: str = Field(..., description="Mode of LLM which user wants", examples=["general"])
    conversation_id : str = Field(..., description="conversation id")
    doc_filter: Optional[list[str]] = Field(None, description="Optional list of document titles to restrict retrieval to")
    execution_mode: Literal["normal", "think"] = Field(
        default="normal",
        description="RAG execution mode: 'normal' (fast, default) or 'think' (full CRAG pipeline)",
    )
    
    
    @field_validator("mode")
    @classmethod
    def check_mode(cls, value):
        allowed_mode = {"doctor", "programmer", "general", "writer", "rag", "reason"}
        if value not in allowed_mode:
            raise ValueError("Wrong mode")
        return value

    @field_validator("execution_mode", mode="before")
    @classmethod
    def default_execution_mode(cls, value):
        if value is None:
            return "normal"
        return value
    


class ChatResponse(BaseModel):
    response:list [str] = Field(..., description="Response send by server")


class DocumentInfo(BaseModel):
    id: str
    doc_title: str
    file_size_mb: float
    chunk_count: int
    uploaded_at: str


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]


class UploadResponse(BaseModel):
    message: str
    document: str
    chunks: int
    
    
class NewChat(BaseModel):
    user_id: str = Field(..., description="User id", examples=["user1"])
    mode: str = Field(..., description="Mode of LLM which user wants", examples=["general"])
    
    @field_validator("mode")
    @classmethod
    def check_mode(cls, value):
        allowed_mode = {"doctor", "programmer", "general", "writer", "rag", "reason"}
        if value not in allowed_mode:
            raise ValueError("Wrong mode")
        return value
    

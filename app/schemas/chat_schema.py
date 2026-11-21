from typing import Optional
from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    query: str = Field(..., description="Query send by user", examples=["Who are you?"])
    user_id:str = Field(..., description="User id", examples=["user1"])
    mode: str = Field(..., description="Mode of LLM which user wants", examples=["general"])
    conversation_id : str = Field(..., description="conversation id")
    doc_filter: Optional[list[str]] = Field(None, description="Optional list of document titles to restrict retrieval to")
    
    
    @field_validator("mode")
    @classmethod
    def check_mode(cls, value):
        print(value)
        allowed_mode = {"doctor", "programmer", "general", "writer", "rag", "reason"}
        if value not in allowed_mode:
            raise ValueError("Wrong mode")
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
    

from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    query: str = Field(..., description="Query send by user")
    


class ChatResponse(BaseModel):
    response: str = Field(..., description="Response send by server")

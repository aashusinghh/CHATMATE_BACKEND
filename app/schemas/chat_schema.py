from pydantic import BaseModel, Field, field_validator

class ChatRequest(BaseModel):
    query: str = Field(..., description="Query send by user")
    user_id:str = Field(..., description="User id")
    mode: str = Field(..., description="Mode of LLM which user wants")
    
    @field_validator("mode")
    @classmethod
    def check_mode(cls, value):
        allowed_mode = {"doctor", "programmer", "general"}
        if value not in allowed_mode:
            raise ValueError("Wrong mode")
        return value
    


class ChatResponse(BaseModel):
    response:list [str] = Field(..., description="Response send by server")

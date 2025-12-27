from fastapi import APIRouter
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
load_dotenv()

from app.schemas.chat_schema import ChatRequest, ChatResponse



chat_router = APIRouter()

@chat_router.get("/chat/test")
def chat_test():
    return {"message": "Chat endpoint working!"}


    
# print(os.environ.get("GROQ_API_KEY"))

llm = ChatOpenAI(
    model="llama-3.1-8b-instant",
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

    
@chat_router.post("/chat/generate")
def generate_response( req:ChatRequest):
    # print(id)
    # print(req)
    res = llm.invoke(req.query)
    # print(res)
    return res 
    # return ChatResponse({"response": res})


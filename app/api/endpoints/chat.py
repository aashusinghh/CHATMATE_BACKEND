from fastapi import APIRouter
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
load_dotenv()


chat_router = APIRouter()

@chat_router.get("/chat/test")
def chat_test():
    return {"message": "Chat endpoint working!"}

class ResponseS(BaseModel):
    query:str = Field(..., description="Query of person")
    
# print(os.environ.get("GROQ_API_KEY"))

llm = ChatOpenAI(
    model="llama-3.1-8b-instant",
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

@chat_router.post("/chat/generate")
def generate_response( req:ResponseS):
    # print(id)
    # print(req)
    res = llm.invoke(req.query)
    return res


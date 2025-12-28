from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.services.llm_services import openai_llm
from app.agents.graphs import build_graph
from app.schemas.chat_schema import ChatRequest, ChatResponse
from app.utils.prompts import PROMPTS


chat_router = APIRouter()
workflow = build_graph() 


@chat_router.get("/chat/test")
def chat_test():
    return {"message": "Chat endpoint working!"}

# print(os.environ.get("GROQ_API_KEY"))

    
@chat_router.post("/chat/generate")
def generate_response( req:ChatRequest):
    # print(id)
    # print(req)
    # req.mode 
    initial_state = {
        "mode":"General",
        "user_query": req.query,
        "user_id": req.user_id,
        "messages":[req.query],
        "system_prompt": PROMPTS[req.mode]
    }
    try:
        res = workflow.invoke(initial_state)
    except Exception as e :
        print(e)
    print(res)
    return res["messages"]


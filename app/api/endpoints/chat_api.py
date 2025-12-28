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
        config1 = {"configurable": {"thread_id": initial_state["user_id"]}}
        res = workflow.invoke(initial_state, config=config1)
        return res["messages"]
    except Exception as e :
        print(e)
        return {}
    # print(res)


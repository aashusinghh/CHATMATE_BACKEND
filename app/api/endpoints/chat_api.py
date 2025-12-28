from fastapi import APIRouter,HTTPException, status
from fastapi.responses import JSONResponse
from langchain_core.messages import HumanMessage, AIMessage

from app.agents.graphs import build_graph
from app.schemas.chat_schema import ChatRequest, ChatResponse
from app.utils.prompts import PROMPTS
import logging

chat_router = APIRouter()
logger = logging.getLogger(__name__)

@chat_router.get("/chat/test")
def chat_test():
    return {"message": "Chat endpoint working!"}


@chat_router.post("/chat/generate")
async def generate_response( req:ChatRequest):

    initial_state = {
        "mode": req.mode,
        "user_query": req.query,
        "user_id": req.user_id,
        "messages":[HumanMessage(content=req.query)],
        "system_prompt": PROMPTS[req.mode],
        "llm_response":None
    }
    try:
        config1 = {"configurable": {"thread_id": initial_state["user_id"]}}
        workflow = await build_graph()
        res = await workflow.ainvoke(initial_state, config=config1)
        llm_res = res.get("llm_response", "")
       
        return JSONResponse(status_code=200, content={"messages": llm_res})
    except Exception as e :
        logger.exception(e)
        return {}

@chat_router.get("/conversations/{user_id}")
async def get_conversation(user_id:str):
    
    try:
        config = {"configurable": {"thread_id": user_id}}
        workflow = await build_graph()
        print("getting state")
        state = await workflow.aget_state(config)
        print(state)
        messages = state.values.get("messages", [])
        
        result = []
        for msg in messages:
            role = (
                "user" if isinstance(msg, HumanMessage)
                else "assistant" if isinstance(msg, AIMessage)
                else "system"
            )
            result.append({"role": role, "content": msg.content})
        return JSONResponse(status_code=200, content={"messages": result})
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fetch conversation"
        )


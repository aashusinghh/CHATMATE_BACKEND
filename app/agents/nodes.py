
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import logging

from app.agents.state import ChatState

from app.services.llm_services import openai_llm

MAX_HISTORY = 3
SUMMARY_TRIGGER = 8

logger = logging.getLogger(__name__)
MAX_HISTORY = 8

async def generate_response(state:ChatState ):
    
    message = [
        SystemMessage(content=state["system_prompt"]),
        *state["messages"][-MAX_HISTORY:]
    ]

    try:
        res = await openai_llm.ainvoke(message)
        ai_msg = AIMessage(content=res.content)
        return {
            "llm_response": res.content,
            "messages": [ai_msg]
        }
    except Exception as e:
        logger.exception("LLM invocation failed")
        return {
            "llm_response": "Sorry, I couldn't process your request right now.",
            "messages": []
        }
    # pass









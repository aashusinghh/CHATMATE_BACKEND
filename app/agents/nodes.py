
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import logging

from app.agents.state import ChatState

from app.services.llm_services import openai_search_llm, medical_llm, programmer_llm, writter_llm


logger = logging.getLogger(__name__)
MAX_HISTORY = 8

async def generate_response(state:ChatState ):
    # print(state["messages"])
    
    # print("\n\n\n")
    message = [
        SystemMessage(content=state["system_prompt"]),
        *state["messages"][-MAX_HISTORY:]
    ]

    try:
        res = await openai_search_llm.ainvoke(message)
        ai_msg = AIMessage(content=res.content)
        return {
            "llm_response": res.content,
            "messages": [res]
        }
    except Exception as e:
        logger.exception("LLM invocation failed")
        return {
            "llm_response": "Sorry, I couldn't process your request right now.",
            "messages": []
        }
    # pass
    
async def medical_chat_response(state:ChatState):
    
    # print(state["messages"])
    print("medical_chat_response")
    
    # print("\n\n\n")
    message = [
        SystemMessage(content=state["system_prompt"]),
        *state["messages"][-MAX_HISTORY:]
    ]
    
    print(message)

    try:
        res = await medical_llm.ainvoke(message)
        ai_msg = AIMessage(content=res.content)
        return {
            "llm_response": res.content,
            "messages": [res]
        }
    except Exception as e:
        logger.exception("LLM invocation failed")
        return {
            "llm_response": "Sorry, I couldn't process your request right now.",
            "messages": []
        }
        
        
async def programmer_chat_response(state:ChatState):
    
    # print(state["messages"])
    
    # print("\n\n\n")
    print("programmer_chat_response")
    
    message = [
        SystemMessage(content=state["system_prompt"]),
        *state["messages"][-MAX_HISTORY:]
    ]

    try:
        res = await programmer_llm.ainvoke(message)
        ai_msg = AIMessage(content=res.content)
        return {
            "llm_response": res.content,
            "messages": [res]
        }
    except Exception as e:
        logger.exception("LLM invocation failed")
        return {
            "llm_response": "Sorry, I couldn't process your request right now.",
            "messages": []
        }
        
        
async def writer_chat_response(state:ChatState):
    
    # print(state["messages"])
    
    # print("\n\n\n")
    print("writer_chat_response")

    message = [
        SystemMessage(content=state["system_prompt"]),
        *state["messages"][-MAX_HISTORY:]
    ]

    try:
        res = await writter_llm.ainvoke(message)
        ai_msg = AIMessage(content=res.content)
        return {
            "llm_response": res.content,
            "messages": [res]
        }
    except Exception as e:
        logger.exception("LLM invocation failed")
        return {
            "llm_response": "Sorry, I couldn't process your request right now.",
            "messages": []
        }
        
        
async def search_chat_response(state:ChatState):
    
    # print(state["messages"])
    
    # print("\n\n\n")
    print("search_chat_response")

    message = [
        SystemMessage(content=state["system_prompt"]),
        *state["messages"][-MAX_HISTORY:]
    ]

    try:
        res = await openai_search_llm.ainvoke(message)
        ai_msg = AIMessage(content=res.content)
        return {
            "llm_response": res.content,
            "messages": [res]
        }
    except Exception as e:
        logger.exception("LLM invocation failed")
        return {
            "llm_response": "Sorry, I couldn't process your request right now.",
            "messages": []
        }

def route_to_mode(state: ChatState) -> str:
    if state["mode"] == "doctor":
        return "medical_node"
    elif state["mode"] == "writer":
        return "writer_node"
    elif state["mode"] == "programmer":
        return "programmer_node"
    else:
        return "search_node"
    
async def route_mode(state: ChatState):
    return state









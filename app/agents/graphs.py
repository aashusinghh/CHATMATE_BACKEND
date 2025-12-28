from langgraph.graph import START,END
from langgraph.graph import StateGraph
from app.agents.state import ChatState

from app.agents.nodes import generate_response

def build_graph():
    chatmate_conversation_graph = StateGraph(ChatState)

    chatmate_conversation_graph.add_node("generate_response", generate_response)

    chatmate_conversation_graph.add_edge(START, "generate_response")
    chatmate_conversation_graph.add_edge("generate_response" ,END)

    workflow = chatmate_conversation_graph.compile()
    
    return workflow

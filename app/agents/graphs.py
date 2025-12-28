from langgraph.graph import START,END
from langgraph.graph import StateGraph
from langgraph.checkpoint.memory import InMemorySaver  
from langgraph.graph import StateGraph



from app.agents.state import ChatState
from app.agents.nodes import generate_response


def build_graph():
    chatmate_conversation_graph = StateGraph(ChatState)

    chatmate_conversation_graph.add_node("generate_response", generate_response)

    chatmate_conversation_graph.add_edge(START, "generate_response")
    chatmate_conversation_graph.add_edge("generate_response" ,END)
    checkpointer = InMemorySaver()  

    # workflow = chatmate_conversation_graph.compile()
    workflow = chatmate_conversation_graph.compile(checkpointer=checkpointer)
    
    return workflow

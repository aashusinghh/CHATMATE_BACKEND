from langgraph.graph import START,END
from langgraph.graph import StateGraph
from langgraph.checkpoint.memory import InMemorySaver  
from langgraph.graph import StateGraph
from dotenv import load_dotenv
from app.agents.state import ChatState
from app.agents.nodes import generate_response
load_dotenv()

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore 


import os
import logging

from langgraph.checkpoint.postgres import PostgresSaver


from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore
from app.agents.state import ChatState
from app.agents.nodes import generate_response
import os

# graphs.py
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

# graphs.py
import os
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from app.agents.state import ChatState
from app.agents.nodes import generate_response

_workflow = None
_checkpointer_cm = None
_checkpointer = None

async def build_graph():
    global _workflow, _checkpointer_cm, _checkpointer

    if _workflow is not None:
        return _workflow

    graph = StateGraph(ChatState)
    graph.add_node("generate_response", generate_response)
    graph.add_edge(START, "generate_response")
    graph.add_edge("generate_response", END)

    db_url = os.environ.get("POSTGRES_URL")

    # async context manager
    _checkpointer_cm = AsyncPostgresSaver.from_conn_string(db_url)

    # manually enter it
    _checkpointer = await _checkpointer_cm.__aenter__()
    await _checkpointer.setup()
    _workflow = graph.compile(checkpointer=_checkpointer)
    print("Graph compiled with async Postgres checkpointer")

    return _workflow



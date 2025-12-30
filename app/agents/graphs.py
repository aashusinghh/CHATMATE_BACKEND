# from langgraph.graph import START, END, StateGraph
# from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
# from dotenv import load_dotenv
# import os

# from app.agents.state import ChatState
# from app.agents.nodes import generate_response

# load_dotenv()

# _workflow = None
# _checkpointer_cm = None

# async def build_graph():
#     global _workflow, _checkpointer_cm

#     if _workflow is not None:
#         return _workflow  

#     graph = StateGraph(ChatState)
#     graph.add_node("generate_response", generate_response)
#     graph.add_edge(START, "generate_response")
#     graph.add_edge("generate_response", END)

#     db_url = os.environ["POSTGRES_URL"]

#     _checkpointer_cm = AsyncPostgresSaver.from_conn_string(db_url)

#     checkpointer = await _checkpointer_cm.__aenter__()
#     _workflow = graph.compile(checkpointer=checkpointer)


#     return _workflow



from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from dotenv import load_dotenv
import os
import psycopg

from app.agents.state import ChatState
from app.agents.nodes import generate_response

load_dotenv()

_workflow = None
_checkpointer_cm = None
_checkpointer = None

original_connect = psycopg.AsyncConnection.connect

@classmethod
async def patched_connect(cls, conninfo="", **kwargs):
    kwargs['prepare_threshold'] = 0  
    return await original_connect(conninfo, **kwargs)

psycopg.AsyncConnection.connect = patched_connect

async def build_graph():
    global _workflow, _checkpointer_cm, _checkpointer

    if _workflow is not None:
        return _workflow

    graph = StateGraph(ChatState)
    graph.add_node("generate_response", generate_response)
    graph.add_edge(START, "generate_response")
    graph.add_edge("generate_response", END)

    db_url = os.environ["POSTGRES_URL"]

    _checkpointer_cm = AsyncPostgresSaver.from_conn_string(db_url)
    _checkpointer = await _checkpointer_cm.__aenter__()

    _workflow = graph.compile(checkpointer=_checkpointer)
    return _workflow


async def close_graph():
    global _checkpointer_cm
    if _checkpointer_cm:
        await _checkpointer_cm.__aexit__(None, None, None)
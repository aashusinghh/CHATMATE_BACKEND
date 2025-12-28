
from fastapi import FastAPI
from app.api.api import api_router
from contextlib import asynccontextmanager
from dotenv import load_dotenv

from app.agents.graphs import build_graph, _checkpointer_cm
load_dotenv()

@asynccontextmanager
async def lifespan(app: FastAPI):
    await build_graph()
    yield
    if _checkpointer_cm:
        await _checkpointer_cm.__aexit__(None, None, None)

app = FastAPI(lifespan=lifespan)


@app.get("/")
def home_route():
    return {"message": "home"}


app.include_router(api_router, prefix="/api/v1")
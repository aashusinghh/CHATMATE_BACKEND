
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.api import api_router
from contextlib import asynccontextmanager
from dotenv import load_dotenv
import os

from app.agents.graphs import build_graph
from app.agents.graphs import build_graph, _checkpointer_cm
load_dotenv()

@asynccontextmanager
async def lifespan(app: FastAPI):
    await build_graph()   # ✅ build once
    yield
    if _checkpointer_cm:
        await _checkpointer_cm.__aexit__(None, None, None)

app = FastAPI(lifespan=lifespan)

origins = [
  os.environ.get("DEV_ORIGIN"),
  os.environ.get("PROD_ORIGIN")
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home_route():
    return {"message": "home"}


app.include_router(api_router, prefix="/api/v1")
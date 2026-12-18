"""
app/main.py

FastAPI application entrypoint.
- Centralized configuration via settings.
- Proper lifespan management (build_graph / close_graph + model warmup).
- Structured logging configuration.
- CORS middleware with origin resolution.
- Clean health check and API routing.
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

from app.core.config import settings
from app.api.api import api_router
from app.agents.graphs import build_graph, close_graph
from app.services.retrieval_services import get_embeddings, get_reranker

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("chatmate")


def _warmup_models():
    """Preload embedding and cross-encoder models so the first RAG request is fast."""
    try:
        get_embeddings()
        get_reranker()
        logger.info("Embedding and Cross-Encoder models warmed up.")
    except Exception as e:
        logger.warning("Model warmup warning: %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting ChatMate backend (Environment: %s)...", settings.ENV)
    warmup_task = asyncio.create_task(asyncio.to_thread(_warmup_models))
    try:
        await build_graph()
        logger.info("LangGraph agentic workflow compiled.")
    except Exception as e:
        logger.warning("Graph pre-compilation warning (keys may not be set): %s", e)
    yield
    if not warmup_task.done():
        warmup_task.cancel()
    logger.info("Shutting down ChatMate backend...")
    await close_graph()
    logger.info("Resources cleaned up successfully.")


app = FastAPI(
    title="ChatMate API",
    version="2.0.0",
    description="Multi-mode AI chat assistant with Advanced Agentic Corrective RAG.",
    lifespan=lifespan,
)

logger.info("Configured CORS origins: %s", settings.cors_origins)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home_route():
    return {"message": "ChatMate API is running", "environment": settings.ENV}


app.include_router(api_router, prefix="/api/v1")

"""
app/services/llm_services.py

Centralized factory and registry for all LLM instances and tools.
Prevents duplicate instances, scattered API key accesses, and inconsistent configurations.
"""

from typing import Optional
from functools import lru_cache
from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun
from app.core.config import settings


@lru_cache()
def get_search_tool() -> DuckDuckGoSearchRun:
    """Singleton instance of DuckDuckGoSearchRun."""
    return DuckDuckGoSearchRun(region="us-en")


def create_chat_llm(
    model: Optional[str] = None,
    temperature: float = 0.7,
    streaming: bool = True,
) -> ChatOpenAI:
    """Factory helper to build a ChatOpenAI client with project defaults."""
    return ChatOpenAI(
        model=model or settings.DEFAULT_LLM_MODEL,
        api_key=settings.GROQ_API_KEY,
        base_url=settings.OPENAI_API_BASE,
        temperature=temperature,
        streaming=streaming,
    )


# --- Reusable Shared LLMs ---
# General / Default chat model (streaming enabled)
default_chat_llm = create_chat_llm(model=settings.DEFAULT_LLM_MODEL, streaming=True)

# Fast utility model for query expansion, grading, summarization, etc. (deterministic temp=0)
fast_llm_deterministic = create_chat_llm(
    model=settings.FAST_LLM_MODEL,
    temperature=0.0,
    streaming=False,
)

# Fast utility model for creative expansion (temp=0.7)
fast_llm_creative = create_chat_llm(
    model=settings.FAST_LLM_MODEL,
    temperature=0.7,
    streaming=False,
)

# Search LLM with bound DuckDuckGo tool
search_tool = get_search_tool()
openai_search_llm = default_chat_llm.bind_tools([search_tool])

# Named aliases preserved for backward compatibility
medical_llm = default_chat_llm
writter_llm = default_chat_llm
programmer_llm = default_chat_llm
search_llm = default_chat_llm
reason_llm_a = default_chat_llm
reason_llm_b = default_chat_llm
reason_synthesizer_llm = default_chat_llm

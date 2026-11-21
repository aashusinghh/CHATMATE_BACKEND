from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_community.tools import DuckDuckGoSearchRun
import os
load_dotenv()

search_tool = DuckDuckGoSearchRun(region="us-en")


medical_llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    streaming=True,
)
writter_llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    streaming=True,
)
programmer_llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    streaming=True,
)
search_llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    streaming=True,
)

tools = [search_tool]
openai_search_llm= search_llm.bind_tools(tools)


reason_llm_a = ChatOpenAI(
    model="openai/gpt-oss-120b",
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    streaming=True,
)

reason_llm_b = ChatOpenAI(
    model="openai/gpt-oss-120b",
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    streaming=True,
)

reason_synthesizer_llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    streaming=True,
)
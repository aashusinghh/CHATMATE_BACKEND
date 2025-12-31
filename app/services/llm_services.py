from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_community.tools import DuckDuckGoSearchRun
import os
load_dotenv()

search_tool = DuckDuckGoSearchRun(region="us-en")


medical_llm = ChatOpenAI(
    # model="groq/compound",
    model="meta-llama/llama-4-maverick-17b-128e-instruct",
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
writter_llm = ChatOpenAI(
    # model="groq/compound",
    model="meta-llama/llama-4-maverick-17b-128e-instruct",
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
programmer_llm = ChatOpenAI(
    # model="groq/compound",
    model="meta-llama/llama-4-maverick-17b-128e-instruct",
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
search_llm = ChatOpenAI(
    # model="groq/compound",
    model="meta-llama/llama-4-maverick-17b-128e-instruct",
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

tools = [search_tool]
openai_search_llm= search_llm.bind_tools(tools)
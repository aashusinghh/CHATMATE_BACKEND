from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
load_dotenv()

openai_llm = ChatOpenAI(
    model="groq/compound",
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
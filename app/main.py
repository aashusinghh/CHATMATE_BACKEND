
from fastapi import FastAPI
from app.api.api import api_router

from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

@app.get("/")
def home_route():
    return {"message": "home"}


app.include_router(api_router, prefix="/api/v1")
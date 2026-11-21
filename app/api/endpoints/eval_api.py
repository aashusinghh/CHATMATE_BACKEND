"""
app/api/endpoints/eval_api.py

Evaluation API endpoints for benchmark scoring.
"""

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional
from app.services.evaluation_services import evaluate_rag_pipeline
from app.core.deps import get_current_user

eval_router = APIRouter()


class EvalRequest(BaseModel):
    questions: List[str] = Field(..., description="List of evaluation questions")
    ground_truths: Optional[List[str]] = Field(default=[], description="Expected reference answers")
    contexts: List[List[str]] = Field(..., description="Retrieved chunks for each query")
    answers: List[str] = Field(..., description="System generated answers")


@eval_router.post("/eval/run")
async def run_evaluation(
    req: EvalRequest,
    current_user: dict = Depends(get_current_user),
):
    if len(req.questions) != len(req.answers):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="questions and answers must match in length",
        )

    results = await evaluate_rag_pipeline(
        questions=req.questions,
        ground_truths=req.ground_truths or [],
        contexts_list=req.contexts,
        answers=req.answers,
    )
    return JSONResponse(status_code=200, content={"evaluation": results})

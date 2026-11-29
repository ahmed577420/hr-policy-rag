"""API: receives a question, calls the RAG code, and returns JSON."""
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag import answer_question

app = FastAPI(title="HR Policy RAG API")
logger = logging.getLogger(__name__)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@app.get("/health")
def health():
    # This confirms only that the API process responds, not that Gemini is ready.
    return {"status": "ok"}


@app.post("/ask")
def ask(body: QuestionRequest):
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Please enter a question.")
    try:
        return answer_question(question)
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("Configuration or document error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("RAG request failed")
        raise HTTPException(status_code=502, detail="Could not complete the request. Check the API logs and Gemini configuration.") from exc

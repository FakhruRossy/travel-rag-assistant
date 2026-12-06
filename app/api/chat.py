"""POST /chat endpoint."""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.api.ratelimit import rate_limit
from app.rag import pipeline
from app.rag.errors import (
    EmbeddingQuotaError, EmbeddingUnavailableError, LLMQuotaError, LLMUnavailableError, RetrievalDBError,
)

router = APIRouter()


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=500)


class SourceOut(BaseModel):
    filename: str | None
    page: int | None
    similarity: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
    model: str | None
    cached: bool


@router.post("/chat", response_model=ChatResponse, dependencies=[Depends(rate_limit)])
def chat(body: ChatRequest) -> ChatResponse:
    # Sync endpoint: FastAPI runs it in a worker thread (embedding/DB/HTTP block)
    try:
        res = pipeline.ask(body.question)
    except RetrievalDBError:
        raise HTTPException(503, "Database sedang bermasalah. Coba lagi nanti.")
    except LLMQuotaError:
        raise HTTPException(
            429,
            "Kuota model AI sedang habis. Coba lagi beberapa menit lagi.",
            headers={"Retry-After": "60"},
        )
    except EmbeddingQuotaError as exc:
        raise HTTPException(
            429,
            "Kuota layanan pencarian sedang habis. Coba lagi nanti.",
            headers={"Retry-After": str(int(exc.retry_after) + 1)},
        )
    except EmbeddingUnavailableError:
        raise HTTPException(502, "Layanan pencarian sedang tidak tersedia.")
    except LLMUnavailableError:
        raise HTTPException(502, "Layanan model AI sedang tidak tersedia.")
    return ChatResponse(
        answer=res.answer,
        sources=[SourceOut(filename=s.filename, page=s.page, similarity=s.similarity) for s in res.sources],
        model=res.model,
        cached=res.cached,
    )

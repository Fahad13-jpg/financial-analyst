"""Web app. Run: python -m uvicorn app:app"""
import logging
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag.answer import citations
from rag.gemini import DailyLimitReached, GeminiUnavailable
from rag.pipeline import Pipeline

PAGE = Path(__file__).parent / "web" / "index.html"
PER_VISITOR = 8  # questions per minute, so one visitor cannot use up the free quota
log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = Pipeline()
    yield


app = FastAPI(title="Financial Filings Analyst", lifespan=lifespan)
recent: dict[str, deque] = defaultdict(deque)
lock = Lock()


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    doc: str | None = None


def visitor_address(request: Request) -> str:
    """On Vercel every request comes from its proxy, which puts the real address in a header.

    Elsewhere that header is ignored, because visitors could fake it.
    """
    if os.getenv("VERCEL"):
        return request.headers.get("x-real-ip", "unknown")
    return request.client.host if request.client else "unknown"


def limit(visitor: str) -> None:
    now = time.monotonic()
    with lock:
        times = recent[visitor]
        while times and now - times[0] > 60:
            times.popleft()
        if len(times) >= PER_VISITOR:
            raise HTTPException(429, "Too many questions. Please wait a minute.")
        times.append(now)


@app.get("/")
def home() -> FileResponse:
    return FileResponse(PAGE)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/documents")
def documents(request: Request) -> list[dict]:
    return [{"id": d["id"], "label": d["label"]} for d in request.app.state.pipeline.documents]


@app.post("/api/ask")
def ask(body: Question, request: Request) -> dict:
    pipeline = request.app.state.pipeline
    if body.doc and body.doc not in pipeline.labels:
        raise HTTPException(404, "Unknown report.")
    limit(visitor_address(request))
    start = time.perf_counter()
    try:
        answer = pipeline.ask(body.question, doc=body.doc)
    except DailyLimitReached:
        raise HTTPException(503, "The free daily limit of this demo is used up. Please try again tomorrow.")
    except GeminiUnavailable as error:
        log.error("%s", error)
        raise HTTPException(502, "The AI service did not respond. Please try again.")
    cited = citations(answer.text)
    return {
        "answer": answer.text,
        "unsupported": answer.unsupported,
        "seconds": round(time.perf_counter() - start, 1),
        "sources": [
            {
                "label": pipeline.labels[chunk.doc],
                "page": chunk.page,
                "text": chunk.text,
                "cited": (pipeline.labels[chunk.doc], chunk.page) in cited,
            }
            for chunk in answer.chunks
        ],
    }

"""
FASTAPI APPLICATION — serves the RAG system as a REST API.

Endpoints:
  POST /ask          — ask a question, get a grounded answer with citations
  GET  /health       — check if the system is ready
  GET  /stats        — total queries, avg latency, avg tokens
  GET  /docs         — auto-generated Swagger UI (built into FastAPI)

Usage:
  uvicorn app:app --reload --port 8000
  Then open: http://localhost:8000/docs
"""

import time
from collections import defaultdict
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import config
from rag_chain import ask, get_llm
from retriever import load_vector_db


# ── Global state (loaded once at startup) ──────────────────────────────────
db = None
llm = None
_stats = defaultdict(float)
_stats["total_queries"] = 0
_stats["total_latency_ms"] = 0
_stats["total_tokens"] = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    global db, llm
    print("Loading vector database...")
    db = load_vector_db()
    print("Loading LLM...")
    llm = get_llm()
    print("RAG system ready.")
    yield
    # cleanup on shutdown (nothing needed for ChromaDB)


app = FastAPI(
    title="Drug Discovery RAG Assistant",
    description=(
        "Ask natural language questions about drug discovery, molecular biology, "
        "and protein-ligand binding. Answers are grounded in PubMed research papers."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Request / Response schemas ──────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=5,
        max_length=500,
        example="What GCN architectures have been used for protein-ligand binding?",
    )
    top_k: int = Field(default=5, ge=1, le=10, description="Number of papers to retrieve")


class Source(BaseModel):
    pmid: str
    title: str
    year: str
    score: float
    url: str


class AnswerResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    latency_ms: int
    tokens_used: int


class HealthResponse(BaseModel):
    status: str
    chunks_in_db: int
    llm_model: str
    embedding_model: str


class StatsResponse(BaseModel):
    total_queries: int
    avg_latency_ms: float
    avg_tokens_per_query: float
    total_tokens_used: int


# ── Endpoints ───────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
def health():
    """Check system status and database size."""
    if db is None:
        raise HTTPException(status_code=503, detail="Database not loaded")
    return HealthResponse(
        status="ok",
        chunks_in_db=db._collection.count(),
        llm_model=config.OPENAI_MODEL if not config.USE_LOCAL_LLM else config.LOCAL_MODEL_NAME,
        embedding_model=config.EMBEDDING_MODEL,
    )


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    """
    Ask a drug discovery question. Returns an answer grounded in PubMed papers.

    The answer includes PMID citations for every claim.
    If the retrieved papers don't contain the answer, the system says so rather than hallucinating.
    """
    if db is None or llm is None:
        raise HTTPException(status_code=503, detail="System not ready")

    result = ask(request.question, db, top_k=request.top_k, llm=llm)

    # update stats
    _stats["total_queries"] += 1
    _stats["total_latency_ms"] += result["latency_ms"]
    _stats["total_tokens"] += result["tokens_used"]

    return AnswerResponse(**result)


@app.get("/stats", response_model=StatsResponse)
def stats():
    """Query statistics — useful for cost tracking and performance monitoring."""
    n = int(_stats["total_queries"])
    return StatsResponse(
        total_queries=n,
        avg_latency_ms=round(_stats["total_latency_ms"] / n, 1) if n else 0,
        avg_tokens_per_query=round(_stats["total_tokens"] / n, 1) if n else 0,
        total_tokens_used=int(_stats["total_tokens"]),
    )


@app.get("/")
def root():
    return {
        "message": "Drug Discovery RAG Assistant",
        "docs": "/docs",
        "health": "/health",
    }

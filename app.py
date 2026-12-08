"""
FastAPI application — Drug Discovery RAG Assistant

Endpoints:
  POST /ask              — single-turn Q&A with PMID citations
  POST /ask/stream       — same, but streams tokens via SSE
  POST /chat             — multi-turn conversational chat (creates a new session)
  POST /chat/{session_id} — continue an existing session
  GET  /sessions         — list all active sessions
  DELETE /sessions/{id}  — delete a session
  GET  /health           — system status
  GET  /stats            — query metrics
  GET  /docs             — Swagger UI

Usage:
  uvicorn app:app --reload --port 8000
"""

import json
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage

import config
from rag_chain import ask, get_llm, SYSTEM_PROMPT
from retriever import load_vector_db, retrieve, format_context
from chat import chat, get_or_create_session, list_sessions, delete_session


# ── Global state ──────────────────────────────────────────────────────────────
db = None
llm = None
hybrid_retriever = None
_stats: dict = defaultdict(float)
_stats["total_queries"] = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    global db, llm, hybrid_retriever

    print("Loading vector database...")
    db = load_vector_db()

    if config.USE_HYBRID_SEARCH:
        from hybrid_retriever import HybridRetriever
        hybrid_retriever = HybridRetriever(db)

    if config.USE_RERANKING:
        from reranker import get_reranker
        get_reranker()

    print("Loading LLM...")
    llm = get_llm()
    print("RAG system ready.")
    yield


app = FastAPI(
    title="Drug Discovery RAG Assistant",
    description=(
        "Multi-turn conversational Q&A grounded in PubMed research papers. "
        "Features hybrid BM25+dense retrieval, cross-encoder reranking, "
        "streaming responses, and conversation memory."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


# ── Schemas ───────────────────────────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)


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
    retrieval_mode: str


class ChatResponse(BaseModel):
    session_id: str
    turn: int
    original_question: str
    reformulated_question: str
    answer: str
    sources: list[Source]
    latency_ms: int
    tokens_used: int


class HealthResponse(BaseModel):
    status: str
    chunks_in_db: int
    llm_model: str
    embedding_model: str
    hybrid_search: bool
    reranking: bool


class StatsResponse(BaseModel):
    total_queries: int
    avg_latency_ms: float
    avg_tokens_per_query: float
    total_tokens_used: int


# ── Helper ────────────────────────────────────────────────────────────────────
def _do_retrieval(question: str, top_k: int) -> tuple[list[dict], str]:
    """Returns (chunks, retrieval_mode_label)."""
    fetch_k = max(top_k, config.RERANK_FETCH_K) if config.USE_RERANKING else top_k

    if config.USE_HYBRID_SEARCH and hybrid_retriever:
        chunks = hybrid_retriever.retrieve(question, top_k=fetch_k)
        mode = "hybrid"
    else:
        chunks = retrieve(question, db, top_k=fetch_k)
        mode = "dense"

    if config.USE_RERANKING and len(chunks) > top_k:
        from reranker import rerank
        chunks = rerank(question, chunks, top_n=top_k)
        mode += "+rerank"

    return chunks[:top_k], mode


def _update_stats(result: dict):
    _stats["total_queries"] += 1
    _stats["total_latency_ms"] += result.get("latency_ms", 0)
    _stats["total_tokens"] += result.get("tokens_used", 0)


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
def health():
    if db is None:
        raise HTTPException(status_code=503, detail="Database not loaded")
    return HealthResponse(
        status="ok",
        chunks_in_db=db.index.ntotal,
        llm_model=config.LOCAL_MODEL_NAME if config.USE_LOCAL_LLM else config.OPENAI_MODEL,
        embedding_model=config.EMBEDDING_MODEL,
        hybrid_search=config.USE_HYBRID_SEARCH and hybrid_retriever is not None,
        reranking=config.USE_RERANKING,
    )


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    """Single-turn Q&A. Returns answer grounded in PubMed papers with PMID citations."""
    if db is None or llm is None:
        raise HTTPException(status_code=503, detail="System not ready")

    chunks, mode = _do_retrieval(request.question, request.top_k)
    result = ask(request.question, db, top_k=request.top_k, llm=llm, chunks=chunks)
    _update_stats(result)

    return AnswerResponse(
        question=result["question"],
        answer=result["answer"],
        sources=[Source(**s) for s in result["sources"]],
        latency_ms=result["latency_ms"],
        tokens_used=result["tokens_used"],
        retrieval_mode=mode,
    )


@app.post("/ask/stream")
async def ask_stream(request: QuestionRequest):
    """
    Streaming single-turn Q&A via Server-Sent Events.

    Event types:
      {type: "sources", sources: [...]}   — sent first
      {type: "token",   content: "..."}   — one per streamed token
      {type: "done",    latency_ms: N}    — final event
    """
    if db is None or llm is None:
        raise HTTPException(status_code=503, detail="System not ready")

    async def generate():
        start = time.time()
        chunks, mode = _do_retrieval(request.question, request.top_k)
        context = format_context(chunks)

        sources_data = [
            {
                "pmid": c["pmid"],
                "title": c["title"],
                "year": c["year"],
                "score": c.get("rerank_score", c["score"]),
                "url": c["source"],
            }
            for c in chunks
        ]
        yield f"data: {json.dumps({'type': 'sources', 'sources': sources_data, 'retrieval_mode': mode})}\n\n"

        user_message = (
            f"Research papers retrieved for your question:\n\n{context}\n\n---\n\n"
            f"Question: {request.question}\n\n"
            "Answer based only on the above papers, with PMID citations:"
        )
        messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_message)]

        for chunk in llm.stream(messages):
            token = chunk.content if hasattr(chunk, "content") else str(chunk)
            if token:
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

        latency_ms = int((time.time() - start) * 1000)
        _stats["total_queries"] += 1
        _stats["total_latency_ms"] += latency_ms
        yield f"data: {json.dumps({'type': 'done', 'latency_ms': latency_ms})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/chat", response_model=ChatResponse)
def new_chat(request: ChatRequest):
    """Start a new conversation session. Returns session_id — use it in /chat/{session_id}."""
    if db is None or llm is None:
        raise HTTPException(status_code=503, detail="System not ready")
    return _handle_chat(request, session_id=None)


@app.post("/chat/{session_id}", response_model=ChatResponse)
def continue_chat(session_id: str, request: ChatRequest):
    """Continue an existing conversation session."""
    if db is None or llm is None:
        raise HTTPException(status_code=503, detail="System not ready")
    return _handle_chat(request, session_id=session_id)


def _handle_chat(request: ChatRequest, session_id: str | None) -> ChatResponse:
    result = chat(
        question=request.question,
        db=db,
        llm=llm,
        session_id=session_id,
        top_k=request.top_k,
    )
    _update_stats(result)
    return ChatResponse(
        session_id=result["session_id"],
        turn=result["turn"],
        original_question=result["original_question"],
        reformulated_question=result["reformulated_question"],
        answer=result["answer"],
        sources=[Source(**s) for s in result["sources"]],
        latency_ms=result["latency_ms"],
        tokens_used=result["tokens_used"],
    )


@app.get("/sessions")
def get_sessions():
    """List all active conversation sessions."""
    return {"sessions": list_sessions()}


@app.delete("/sessions/{session_id}")
def remove_session(session_id: str):
    """Delete a conversation session and its history."""
    if not delete_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"deleted": session_id}


@app.get("/stats", response_model=StatsResponse)
def stats():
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
        "name": "Drug Discovery RAG Assistant v2",
        "docs": "/docs",
        "health": "/health",
        "features": ["hybrid-search", "reranking", "streaming", "multi-turn-chat"],
    }

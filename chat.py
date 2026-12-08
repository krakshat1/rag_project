"""
Conversational chat layer — adds multi-turn memory on top of the RAG chain.

Each session stores the last N turns. Follow-up questions are reformulated into
standalone questions before retrieval, so "what else did they find?" becomes
a full, unambiguous query.
"""

import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

from langchain_core.messages import HumanMessage

import config
from rag_chain import ask


@dataclass
class ChatSession:
    session_id: str
    history: list[tuple[str, str]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)


_sessions: dict[str, ChatSession] = {}


def get_or_create_session(session_id: str | None = None) -> ChatSession:
    if session_id and session_id in _sessions:
        session = _sessions[session_id]
        session.last_active = time.time()
        return session
    sid = session_id or str(uuid.uuid4())
    session = ChatSession(session_id=sid)
    _sessions[sid] = session
    return session


def list_sessions() -> list[dict]:
    return [
        {
            "session_id": s.session_id,
            "turns": len(s.history),
            "created_at": s.created_at,
            "last_active": s.last_active,
        }
        for s in _sessions.values()
    ]


def delete_session(session_id: str) -> bool:
    if session_id in _sessions:
        del _sessions[session_id]
        return True
    return False


def _reformulate(question: str, history: list[tuple[str, str]], llm) -> str:
    """Rewrites a follow-up question as a self-contained query."""
    if not history:
        return question

    recent = history[-config.MAX_SESSION_HISTORY:]
    history_text = "\n".join(
        f"User: {q}\nAssistant: {a[:300]}..." for q, a in recent
    )

    prompt = (
        f"Conversation so far:\n{history_text}\n\n"
        f'New message: "{question}"\n\n'
        "If this message is a follow-up that uses pronouns (it, they, this, that) "
        "or implicitly refers to something from the conversation, rewrite it as a "
        "fully self-contained question a researcher could answer without reading the history. "
        "If it is already self-contained, return it unchanged. "
        "Return only the rewritten question, nothing else."
    )

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        reformulated = (response.content or "").strip()
        return reformulated if reformulated else question
    except Exception:
        return question


def chat(
    question: str,
    db,
    llm,
    session_id: str | None = None,
    top_k: int = config.TOP_K,
) -> dict:
    session = get_or_create_session(session_id)

    standalone = _reformulate(question, session.history, llm)

    result = ask(standalone, db, top_k=top_k, llm=llm)
    result["original_question"] = question
    result["reformulated_question"] = standalone
    result["session_id"] = session.session_id
    result["turn"] = len(session.history) + 1

    session.history.append((question, result["answer"]))

    return result

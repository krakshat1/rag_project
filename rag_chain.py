"""
RAG CHAIN — connects retrieval to the LLM and generates a grounded answer.

The system prompt forces:
  - Citation of PMID for every claim
  - "I don't know" when the context doesn't support an answer
  - No hallucination of drug names, numbers, or paper titles
"""

import time
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage, SystemMessage

try:
    from langchain_openai import ChatOpenAI
except ImportError:
    ChatOpenAI = None  # optional — only needed if USE_LOCAL_LLM=false

import config
from retriever import load_vector_db, retrieve, format_context

SYSTEM_PROMPT = """You are a scientific research assistant specializing in drug discovery,
molecular biology, and computational chemistry.

You answer questions ONLY using the provided research paper excerpts.

Rules:
1. Cite the PMID for every factual claim. Format: (PMID:12345678)
2. If the context does not contain enough information, say:
   "The retrieved papers do not contain sufficient information to answer this question."
3. Do NOT invent drug names, numbers, or paper titles.
4. Be precise and use scientific terminology appropriate for a drug discovery researcher.
5. If multiple papers have conflicting findings, mention both.

Format your answer as:
- A direct answer to the question
- Supporting evidence with citations
- (Optional) What additional information would help answer this better
"""


def get_llm():
    """Returns configured LLM — local Ollama (default) or OpenAI."""
    if config.USE_LOCAL_LLM:
        from langchain_ollama import ChatOllama
        print(f"Using local Ollama model: {config.LOCAL_MODEL_NAME}")
        # Ollama must be running — start it from: C:\Users\user\AppData\Local\Programs\Ollama\ollama app.exe
        return ChatOllama(
            model=config.LOCAL_MODEL_NAME,
            temperature=0.0,
            base_url="http://localhost:11434",
        )
    else:
        if ChatOpenAI is None:
            raise ImportError("Install langchain-openai: pip install langchain-openai")
        if not config.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY not set. Keep USE_LOCAL_LLM=true (default) instead."
            )
        return ChatOpenAI(
            model=config.OPENAI_MODEL,
            temperature=config.OPENAI_TEMPERATURE,
            api_key=config.OPENAI_API_KEY,
        )


def ask(
    question: str,
    db: FAISS,
    top_k: int = config.TOP_K,
    llm=None,
    chunks: list[dict] | None = None,
) -> dict:
    """
    Full RAG pipeline: retrieve → build prompt → generate → return result.

    Returns:
      {
        answer: str,
        sources: list of {pmid, title, year, score},
        latency_ms: int,
        tokens_used: int (if OpenAI),
        question: str,
      }
    """
    start = time.time()

    if llm is None:
        llm = get_llm()

    # 1. Retrieve relevant chunks (use pre-retrieved if supplied by caller)
    if chunks is None:
        chunks = retrieve(question, db, top_k=top_k)
    context = format_context(chunks)

    # 2. Build prompt
    user_message = f"""Research papers retrieved for your question:

{context}

---

Question: {question}

Answer based only on the above papers, with PMID citations:"""

    # 3. Generate answer
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    response = llm.invoke(messages)
    answer = response.content if hasattr(response, "content") else str(response)

    latency_ms = int((time.time() - start) * 1000)

    # Extract token usage if available
    tokens_used = 0
    if hasattr(response, "usage_metadata") and response.usage_metadata:
        tokens_used = response.usage_metadata.get("total_tokens", 0)

    sources = [
        {
            "pmid": c["pmid"],
            "title": c["title"],
            "year": c["year"],
            "score": c["score"],
            "url": c["source"],
        }
        for c in chunks
    ]

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "latency_ms": latency_ms,
        "tokens_used": tokens_used,
    }


if __name__ == "__main__":
    db = load_vector_db()
    llm = get_llm()

    questions = [
        "What GCN architectures have been used for protein-ligand binding prediction?",
        "What is the difference between docking score and binding free energy?",
        "How is graph neural network applied to drug discovery?",
    ]

    for q in questions:
        print(f"\n{'='*60}")
        print(f"Q: {q}")
        print("="*60)
        result = ask(q, db, llm=llm)
        print(f"A: {result['answer']}")
        print(f"\nSources ({len(result['sources'])} papers):")
        for s in result["sources"]:
            print(f"  PMID:{s['pmid']} — {s['title'][:60]} ({s['year']}) [score: {s['score']}]")
        print(f"\nLatency: {result['latency_ms']}ms | Tokens: {result['tokens_used']}")

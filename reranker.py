"""
Cross-encoder reranker — improves retrieval precision after initial ANN search.

Uses ms-marco-MiniLM-L-6-v2 (fast, free, runs locally).
Reranks a larger candidate pool down to top_n using query-document scoring.
"""

from sentence_transformers import CrossEncoder
import config

_model: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    global _model
    if _model is None:
        print(f"Loading reranker: {config.RERANKER_MODEL}")
        _model = CrossEncoder(config.RERANKER_MODEL)
    return _model


def rerank(query: str, chunks: list[dict], top_n: int | None = None) -> list[dict]:
    if not chunks:
        return chunks

    top_n = top_n or config.TOP_K
    reranker = get_reranker()

    pairs = [(query, c["content"]) for c in chunks]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)

    result = []
    for chunk, score in ranked[:top_n]:
        chunk = dict(chunk)
        chunk["rerank_score"] = round(float(score), 4)
        result.append(chunk)

    return result

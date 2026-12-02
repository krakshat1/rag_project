"""
RETRIEVAL — loads FAISS index and retrieves relevant chunks for a query.
"""

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

import config


def load_vector_db(faiss_path: str = config.FAISS_PATH) -> FAISS:
    """Loads an existing FAISS index from disk."""
    if not __import__("os").path.exists(faiss_path):
        raise RuntimeError(
            f"No database found at {faiss_path}. Run: python ingest.py"
        )
    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )
    db = FAISS.load_local(
        faiss_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    print(f"Loaded FAISS index: {db.index.ntotal} chunks")
    return db


def retrieve(query: str, db: FAISS, top_k: int = config.TOP_K) -> list[dict]:
    """
    Retrieves top_k most relevant chunks for the query.
    Returns list of dicts: {content, pmid, title, year, source, score}
    """
    results = db.similarity_search_with_relevance_scores(query, k=top_k)
    chunks = []
    for doc, score in results:
        chunks.append({
            "content": doc.page_content,
            "score": round(score, 4),
            "pmid": doc.metadata.get("pmid", ""),
            "title": doc.metadata.get("title", ""),
            "year": doc.metadata.get("year", ""),
            "journal": doc.metadata.get("journal", ""),
            "source": doc.metadata.get("source", ""),
        })
    return chunks


def format_context(chunks: list[dict]) -> str:
    """Formats retrieved chunks into a prompt-ready context block."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(
            f"[Source {i}] PMID:{chunk['pmid']} | {chunk['title']} ({chunk['year']})\n"
            f"{chunk['content']}"
        )
    return "\n\n---\n\n".join(parts)


if __name__ == "__main__":
    db = load_vector_db()
    query = "What GCN architectures are used for protein-ligand binding prediction?"
    chunks = retrieve(query, db)
    print(f"\nQuery: {query}")
    print(f"Retrieved {len(chunks)} chunks:\n")
    for c in chunks:
        print(f"  [{c['score']:.3f}] PMID:{c['pmid']} — {c['title'][:70]}")
        print(f"    {c['content'][:200]}...")
        print()

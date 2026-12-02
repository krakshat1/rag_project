"""
INGESTION PIPELINE — Run this once to build your vector database.

Steps:
  1. Fetch abstracts from PubMed
  2. Chunk each abstract into 512-token pieces with overlap
  3. Embed with sentence-transformers (free, local)
  4. Store in FAISS (fast, stable, no external dependencies)

Usage:
  python ingest.py                     # uses defaults from config.py
  python ingest.py --max 200           # fetch 200 papers per query
  python ingest.py --query "EGFR inhibitors"  # add a custom query
"""

import argparse
import json
import os

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

import config
from pubmed_fetcher import fetch_papers_for_queries


def build_vector_db(
    queries: list[str],
    max_per_query: int = 100,
    faiss_path: str = config.FAISS_PATH,
    reset: bool = False,
) -> FAISS:
    """
    Fetches papers, chunks them, embeds, and stores in FAISS.
    Returns the populated FAISS vector store.
    """
    if reset and os.path.exists(faiss_path):
        import shutil
        shutil.rmtree(faiss_path)
        print(f"Cleared existing database at {faiss_path}")

    # 1. Fetch papers from PubMed
    papers = fetch_papers_for_queries(queries, max_per_query=max_per_query)
    if not papers:
        raise RuntimeError("No papers fetched — check your internet connection.")

    # Save raw papers for reference
    with open("papers_raw.json", "w", encoding="utf-8") as f:
        json.dump(papers, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(papers)} papers to papers_raw.json")

    # 2. Chunk each abstract into LangChain Document objects
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    documents = []
    for paper in papers:
        text = f"Title: {paper['title']}\n\n{paper['abstract']}"
        chunks = splitter.split_text(text)
        for i, chunk in enumerate(chunks):
            documents.append(Document(
                page_content=chunk,
                metadata={
                    "pmid": paper["pmid"],
                    "title": paper["title"],
                    "year": paper["year"],
                    "journal": paper["journal"],
                    "chunk_index": i,
                    "source": f"https://pubmed.ncbi.nlm.nih.gov/{paper['pmid']}/",
                }
            ))

    print(f"\nCreated {len(documents)} chunks from {len(papers)} papers")

    # 3. Load embedding model
    print(f"\nLoading embedding model: {config.EMBEDDING_MODEL}")
    print("(First run downloads ~90MB — this is normal, takes 1-2 minutes)")
    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )

    # 4. Build FAISS index
    print(f"\nBuilding FAISS index and storing at {faiss_path}...")
    db = FAISS.from_documents(documents, embeddings)
    os.makedirs(faiss_path, exist_ok=True)
    db.save_local(faiss_path)

    print(f"\nDone! Vector database ready at: {faiss_path}")
    print(f"Total chunks stored: {db.index.ntotal}")
    return db


def main():
    parser = argparse.ArgumentParser(description="Ingest PubMed papers into FAISS")
    parser.add_argument(
        "--max", type=int,
        default=max(10, config.PUBMED_MAX_RESULTS // max(1, len(config.PUBMED_SEARCH_TERMS))),
        help="Max papers per query"
    )
    parser.add_argument("--query", type=str, default=None, help="Add an extra query")
    parser.add_argument("--reset", action="store_true", help="Delete and rebuild the database")
    args = parser.parse_args()

    queries = config.PUBMED_SEARCH_TERMS.copy()
    if args.query:
        queries.append(args.query)

    build_vector_db(queries=queries, max_per_query=args.max, reset=args.reset)


if __name__ == "__main__":
    main()

import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
WANDB_API_KEY = os.getenv("WANDB_API_KEY", "")
WANDB_PROJECT = os.getenv("WANDB_PROJECT", "drug-discovery-rag")

USE_LOCAL_LLM = os.getenv("USE_LOCAL_LLM", "true").lower() == "true"
LOCAL_MODEL_NAME = os.getenv("LOCAL_MODEL_NAME", "mistral")

FAISS_PATH = os.getenv("FAISS_PATH", "./faiss_db")

# Embedding model (free, runs locally, no API key needed)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Chunking config
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

# Retrieval config
TOP_K = 5

# Hybrid search (BM25 + FAISS with RRF)
USE_HYBRID_SEARCH = os.getenv("USE_HYBRID_SEARCH", "true").lower() == "true"

# Cross-encoder reranking
USE_RERANKING = os.getenv("USE_RERANKING", "true").lower() == "true"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_FETCH_K = 15  # fetch this many before reranking down to TOP_K

# LLM config
OPENAI_MODEL = "gpt-3.5-turbo"
OPENAI_TEMPERATURE = 0.0

# Conversation config
MAX_SESSION_HISTORY = int(os.getenv("MAX_SESSION_HISTORY", "5"))

# PubMed search terms (your research domain)
PUBMED_SEARCH_TERMS = [
    term.strip()
    for term in os.getenv(
        "PUBMED_SEARCH_TERMS",
        "GCN drug discovery,protein ligand binding,graph neural network molecular,drug candidate screening"
    ).split(",")
]
PUBMED_MAX_RESULTS = int(os.getenv("PUBMED_MAX_RESULTS", "500"))

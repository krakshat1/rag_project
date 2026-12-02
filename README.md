# Drug Discovery RAG Assistant

A production-style question-answering system grounded in PubMed research papers, served as a REST API.

**Example query:**
> *"What GCN architectures have been used for protein-ligand binding prediction?"*

**Example answer:**
> Graph Convolutional Networks (GCNs) have been applied to protein-ligand binding by representing molecules as graphs and using spectral or spatial convolutions over atom-bond graphs. Work by Duvenaud et al. (PMID:26812976) introduced learnable molecular fingerprints via GCNs … *(with full PMID citations)*

---

## Architecture

```
INGESTION  (run once)
  PubMed API ──► 500+ abstracts
       │
       ▼ chunk (512 tokens, 64-token overlap)
       ▼ embed (sentence-transformers/all-MiniLM-L6-v2, free & local)
       ▼ index (FAISS)

QUERY  (every request)
  Question ──► embed ──► ANN search top-5
       │
       ▼ build grounded prompt  (retrieved chunks + system prompt)
       ▼ LLM  (Ollama/Mistral local  OR  OpenAI GPT-3.5-turbo)
       ▼ answer + PMID citations  ──► FastAPI JSON response
```

---

## Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Embedding | `all-MiniLM-L6-v2` | Free, local, strong semantic similarity |
| Vector store | FAISS | Zero-dependency, fast ANN search |
| LLM (default) | Ollama + Mistral | Fully local, no API cost |
| LLM (optional) | OpenAI GPT-3.5-turbo | For higher accuracy / evaluation |
| Orchestration | LangChain | Retrieval chains, prompt management |
| API | FastAPI | Async, auto Swagger docs |
| Evaluation | RAGAS | Faithfulness, answer relevancy, context recall |
| Experiment tracking | Weights & Biases | Metric logging across eval runs |

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/krakshat1/drug-discovery-rag.git
cd drug-discovery-rag
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
# Default: runs fully local with Ollama (free)
# Install Ollama from https://ollama.com, then:
ollama pull mistral

# 3. Build the vector database (~5 min, fetches 500 PubMed papers)
python ingest.py

# 4. Start the API
uvicorn app:app --reload --port 8000

# 5. Open Swagger UI
# http://localhost:8000/docs
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/ask` | Ask a drug discovery question; returns answer + citations |
| `GET` | `/health` | System status and DB size |
| `GET` | `/stats` | Query count, avg latency, token usage |
| `GET` | `/docs` | Auto-generated Swagger UI |

**POST /ask — example request:**
```json
{
  "question": "What GCN architectures are used for protein-ligand binding prediction?",
  "top_k": 5
}
```

**Response:**
```json
{
  "question": "...",
  "answer": "Graph Convolutional Networks ... (PMID:26812976) ...",
  "sources": [
    { "pmid": "26812976", "title": "Molecular Graph Convolutions...", "year": "2016", "score": 0.87, "url": "https://pubmed.ncbi.nlm.nih.gov/26812976/" }
  ],
  "latency_ms": 1240,
  "tokens_used": 512
}
```

---

## Evaluation (RAGAS)

Measures four axes against a 20-question held-out set:

| Metric | Description |
|---|---|
| **Faithfulness** | Does the answer stay within retrieved context? (no hallucination) |
| **Answer Relevancy** | Does the answer address the question? |
| **Context Recall** | Were the right papers retrieved? |
| **Context Precision** | Are retrieved chunks on-topic? |

```bash
# Requires OPENAI_API_KEY in .env (RAGAS uses an LLM judge)
python evaluate.py
python evaluate.py --log-wandb   # log to Weights & Biases
```

| Config | Faithfulness | Answer Relevancy | Context Recall | Context Precision |
|---|---|---|---|---|
| MiniLM + Mistral (local) | — | — | — | — |
| MiniLM + GPT-3.5-turbo | — | — | — | — |

> Run `python evaluate.py` and fill in the table above.

---

## Project Structure

```
drug-discovery-rag/
├── app.py              # FastAPI server
├── rag_chain.py        # Retrieval → LLM → answer pipeline
├── retriever.py        # FAISS load + similarity search
├── ingest.py           # PubMed fetch → chunk → embed → index
├── pubmed_fetcher.py   # PubMed E-utilities client
├── evaluate.py         # RAGAS evaluation suite (20 questions)
├── config.py           # All settings (env-driven)
├── requirements.txt
└── .env.example
```

---

## Why This Project

This system demonstrates end-to-end RAG engineering decisions:

- **Anti-hallucination via grounded prompting** — system prompt forces PMID citation for every claim; refuses to answer when context is insufficient
- **Local-first design** — FAISS + Ollama means zero API cost for development; swap in OpenAI for production quality
- **Evaluation pipeline** — RAGAS metrics quantify retrieval and generation quality separately, not just end-to-end accuracy
- **Production-ready API** — FastAPI with Pydantic validation, lifespan management, and observable `/stats` endpoint

---

## License

MIT

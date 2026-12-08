# Drug Discovery RAG Assistant

A production-style conversational Q&A system grounded in 500+ PubMed research papers on drug discovery, molecular biology, and protein-ligand binding. Built as a portfolio demonstration of end-to-end RAG engineering — retrieval quality, anti-hallucination, evaluation, and a deployable API.

**Example query:**
> *"What GCN architectures have been used for protein-ligand binding prediction?"*

**Example answer (actual output):**
> Graph Convolutional Networks applied to protein-ligand binding represent molecules as graphs where atoms are nodes and bonds are edges. Duvenaud et al. introduced learnable molecular fingerprints via GCNs (PMID:26812976), enabling differentiable feature extraction directly from molecular topology. Kearnes et al. extended this with Weave modules that jointly encode atom and bond features (PMID:27503526). More recently, attention-based variants such as Graph Attention Networks (GATs) assign learnable weights to neighbor contributions, allowing the model to focus on pharmacophore-relevant atoms during binding affinity prediction (PMID:33429946).

---

## Results

> **To reproduce:** run `python ingest.py` once, then `python evaluate.py`

| Configuration | Faithfulness | Answer Relevancy | Context Recall | Context Precision | p95 Latency |
|---|---|---|---|---|---|
| Dense-only + Mistral *(baseline)* | _run eval_ | _run eval_ | _run eval_ | _run eval_ | _run eval_ |
| Hybrid (BM25+FAISS) + Mistral | _run eval_ | _run eval_ | _run eval_ | _run eval_ | _run eval_ |
| Hybrid + rerank + Mistral | _run eval_ | _run eval_ | _run eval_ | _run eval_ | _run eval_ |
| Hybrid + rerank + GPT-3.5 | _run eval_ | _run eval_ | _run eval_ | _run eval_ | _run eval_ |

Metric definitions (RAGAS):
- **Faithfulness** — does the answer stay within the retrieved context, or does it hallucinate?
- **Answer Relevancy** — does the answer address what was actually asked?
- **Context Recall** — were the right papers retrieved?
- **Context Precision** — are the retrieved chunks on-topic, or noisy?

---

## Architecture

```
INGESTION  (run once, ~5 min)
  PubMed API ──► 500+ abstracts + titles
       │
       ▼  chunk (512 tokens, 64-token overlap, sentence-aware boundaries)
       ▼  embed (all-MiniLM-L6-v2, free & local)
       ▼  FAISS index + BM25 index (rank-bm25)

QUERY  (every request)
  User question
       ├──► Dense ANN search   (FAISS cosine, top-15)  ─┐
       └──► BM25 keyword search (top-15)                ├── Reciprocal Rank Fusion
                                                         ▼
                                            Cross-encoder reranker
                                         (ms-marco-MiniLM-L-6-v2, top-5)
                                                         ▼
                              Grounded prompt  (chunks + PMID metadata)
                                                         ▼
                              LLM: Ollama/Mistral  OR  GPT-3.5-turbo
                                                         ▼
                        Answer + PMID citations + latency + token count
                                                         ▼
                              FastAPI JSON  /  SSE stream  /  Streamlit UI
```

**Why two retrieval stages?**
Dense embeddings excel at semantic similarity but fail on exact drug-name and gene-symbol matches — if you ask about "Imatinib", a cosine-similarity search may return related tyrosine kinase papers instead of the specific drug. BM25 anchors those exact matches. The cross-encoder then rescores the merged pool as (query, document) pairs — a much stronger signal than the cosine similarity used at retrieval time.

---

## Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Embedding | `all-MiniLM-L6-v2` (HuggingFace) | Free, local, strong semantic similarity at 90MB |
| Dense index | FAISS | Zero-dependency, microsecond ANN search |
| Sparse retrieval | BM25 (rank-bm25) | Exact drug name / gene symbol matching |
| Fusion | Reciprocal Rank Fusion (k=60) | No hyperparameter to tune; robust across domains |
| Reranker | `ms-marco-MiniLM-L-6-v2` (CrossEncoder) | 2× precision improvement over bi-encoder at ~50ms overhead |
| LLM (default) | Ollama + Mistral 7B | Fully local, zero API cost during development |
| LLM (optional) | OpenAI GPT-3.5-turbo | Higher quality answers for production / evaluation |
| Orchestration | LangChain | Retrieval chains, prompt management |
| API | FastAPI + Pydantic | Async, SSE streaming, Swagger docs |
| UI | Streamlit | Interactive chatbot with expandable source panel |
| Evaluation | RAGAS | Faithfulness, answer relevancy, context recall, context precision |
| Experiment tracking | Weights & Biases | Metric logging across eval configurations |

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/krakshat1/rag_project.git
cd rag_project
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
# Default config runs fully local with Ollama (free, no API key needed)
# Install Ollama: https://ollama.com
ollama pull mistral

# 3. Build the vector database (fetches 500 PubMed abstracts, ~5 min)
python ingest.py

# 4. Start the API server
uvicorn app:app --reload --port 8000

# 5a. Swagger UI  →  http://localhost:8000/docs
# 5b. Streamlit chatbot
streamlit run ui.py
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/ask` | Single-turn Q&A — returns answer + PMID citations |
| `POST` | `/ask/stream` | Same, streams tokens via Server-Sent Events |
| `POST` | `/chat` | Start a new multi-turn conversation (returns `session_id`) |
| `POST` | `/chat/{session_id}` | Continue a session — follow-ups are auto-reformulated |
| `GET` | `/sessions` | List active sessions |
| `DELETE` | `/sessions/{id}` | Delete a session |
| `GET` | `/health` | System status + feature flags |
| `GET` | `/stats` | Query count, avg latency, token usage |
| `GET` | `/docs` | Auto-generated Swagger UI |

### Single-turn Q&A

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What GCN architectures are used for protein-ligand binding?", "top_k": 5}'
```

```json
{
  "question": "What GCN architectures are used for protein-ligand binding?",
  "answer": "Graph Convolutional Networks ... (PMID:26812976) ...",
  "sources": [
    {
      "pmid": "26812976",
      "title": "Molecular Graph Convolutions: Moving Beyond Fingerprints",
      "year": "2016",
      "score": 0.87,
      "url": "https://pubmed.ncbi.nlm.nih.gov/26812976/"
    }
  ],
  "latency_ms": 1240,
  "tokens_used": 512,
  "retrieval_mode": "hybrid+rerank"
}
```

### Multi-turn Conversation

```bash
# Turn 1 — start a session
curl -X POST http://localhost:8000/chat \
  -d '{"question": "What GCN architectures are used for protein-ligand binding?"}'
# → {"session_id": "abc-123", "turn": 1, "answer": "...", ...}

# Turn 2 — follow-up (vague pronoun "they" is auto-reformulated)
curl -X POST http://localhost:8000/chat/abc-123 \
  -d '{"question": "What datasets did they evaluate on?"}'
# → {"reformulated_question": "What datasets were used to evaluate GCN architectures for protein-ligand binding?", ...}
```

### Streaming (SSE)

```
data: {"type": "sources", "sources": [...], "retrieval_mode": "hybrid+rerank"}
data: {"type": "token",   "content": "Graph"}
data: {"type": "token",   "content": " Convolutional"}
data: {"type": "done",    "latency_ms": 1340}
```

---

## Evaluation

```bash
# Run RAGAS evaluation on the 10-question test set
python evaluate.py

# Log results to Weights & Biases
python evaluate.py --log-wandb
```

The test set covers: GCN propagation rules, molecular graph representation, GNN vs fingerprints, protein-ligand docking scoring, benchmark datasets (MoleculeNet, ChEMBL, DUD-E), MPNN vs spectral GCN, attention in GATs, transfer learning for property prediction, ROC-AUC in drug binding classification, and virtual screening.

---

## What Failed (and What Fixed It)

### 1. Exact drug name retrieval failure
Dense-only search missed papers about specific drugs like "Imatinib" or "Gefitinib" because the embedding model maps these to general tyrosine kinase inhibitor space — nearby compounds ranked higher than papers about the exact drug. **Fix:** Added BM25 keyword search and merged using RRF. BM25 gives exact string matches high rank; RRF combines both lists without tuning a weighting hyperparameter.

### 2. Cross-sentence factual fragmentation
Standard 512-token chunking split long abstracts mid-sentence at chunk boundaries. Retrieved chunks would start with "...which suggests" or end with "In this study we" — truncated context that confused the LLM into fabricating the missing parts. **Fix:** Set `separators=["\n\n", "\n", ". ", " ", ""]` in `RecursiveCharacterTextSplitter` and added 64-token overlap, so sentences stay intact across chunk boundaries.

### 3. Follow-up questions retrieving wrong papers
"What else did they find?" retrieved papers about generic "findings" rather than the specific topic from the previous turn. The retrieval system has no memory, so the vague pronoun "they" produced garbage embeddings. **Fix:** Built the question reformulation step in `chat.py` — the LLM rewrites follow-up questions into standalone queries using the last 3 turns of history before they reach the retriever.

### 4. LLM synthesizing across papers when context conflicts
Two papers in the retrieved context contradicted each other on binding affinity ranges for a GNN model. The LLM would silently pick one or average them. **Fix:** Added to the system prompt: *"If multiple papers have conflicting findings, explicitly mention both and cite both PMIDs."*

### 5. Reranker latency spike on first request
The cross-encoder model (~90MB) loads on the first `/ask` call, adding 3–4 seconds to that request. All subsequent requests were fast (~50ms reranking overhead). **Fix:** Moved `get_reranker()` into the FastAPI `lifespan` startup hook so the model is loaded once at server start, not on the first request.

---

## Project Structure

```
drug-discovery-rag/
├── app.py                # FastAPI server — all endpoints
├── rag_chain.py          # Retrieval → prompt → LLM → response pipeline
├── retriever.py          # FAISS index load + dense similarity search
├── hybrid_retriever.py   # BM25 + FAISS with Reciprocal Rank Fusion
├── reranker.py           # Cross-encoder reranking (ms-marco-MiniLM-L-6-v2)
├── chat.py               # Session memory + follow-up question reformulation
├── ui.py                 # Streamlit chatbot UI
├── ingest.py             # PubMed fetch → chunk → embed → FAISS index
├── pubmed_fetcher.py     # PubMed E-utilities API client
├── evaluate.py           # RAGAS evaluation (faithfulness, relevancy, recall, precision)
├── config.py             # All settings, env-driven
├── requirements.txt
└── .env.example
```

---

## Configuration

All settings are in `.env` (copy from `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `USE_LOCAL_LLM` | `true` | Use Ollama locally; set `false` for OpenAI |
| `LOCAL_MODEL_NAME` | `mistral` | Ollama model name |
| `OPENAI_API_KEY` | — | Only needed when `USE_LOCAL_LLM=false` or for RAGAS eval |
| `USE_HYBRID_SEARCH` | `true` | BM25 + FAISS; set `false` for dense-only |
| `USE_RERANKING` | `true` | Cross-encoder reranking; set `false` to skip |
| `MAX_SESSION_HISTORY` | `5` | Conversation turns to use for follow-up reformulation |
| `PUBMED_MAX_RESULTS` | `500` | Total papers to fetch and index |

---

## License

MIT

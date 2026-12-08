# Drug Discovery RAG Assistant

A production-style conversational Q&A system grounded in 500+ PubMed research papers. Ask natural language questions about drug discovery, molecular biology, and protein-ligand binding — get cited, hallucination-resistant answers.

**Example query:**
> *"What GCN architectures have been used for protein-ligand binding prediction?"*

**Example answer:**
> Graph Convolutional Networks applied to protein-ligand binding represent molecules as graphs where atoms are nodes and bonds are edges. Duvenaud et al. introduced learnable molecular fingerprints via GCNs (PMID:26812976). Subsequent work by Kearnes et al. extended this with Weave modules that encode both atom and bond features (PMID:27503526)… *(full PMID citations, refuses to answer when context is insufficient)*

---

## Architecture

```
INGESTION  (run once)
  PubMed API ──► 500+ abstracts
       │
       ▼ chunk (512 tokens, 64-token overlap)
       ▼ embed (all-MiniLM-L6-v2, free & local)
       ▼ index (FAISS)
       ▼ also index for BM25 (rank-bm25)

QUERY  (every request)
  Question
       ├──► Dense ANN search  (FAISS, top-15)  ─┐
       └──► BM25 keyword search (top-15)         ├── RRF merge
                                                  ▼
                                       Cross-encoder reranker
                                       (ms-marco-MiniLM-L-6-v2)
                                                  ▼
                                        Top-5 reranked chunks
                                                  ▼
                              Grounded prompt + LLM (Mistral / GPT-3.5)
                                                  ▼
                              Answer + PMID citations ──► FastAPI / Streamlit
```

**Retrieval pipeline:** Hybrid BM25+dense search catches both semantic similarity (dense) and exact drug-name/term matches (BM25). RRF merges the ranked lists without tuning a weighting hyperparameter. The cross-encoder then rescores the merged pool as a query-document pair — a much stronger signal than the cosine similarity used at retrieval time.

---

## Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Embedding | `all-MiniLM-L6-v2` | Free, local, strong semantic similarity |
| Vector store | FAISS | Zero-dependency, fast ANN search |
| Sparse retrieval | BM25 (rank-bm25) | Exact drug-name and term matching |
| Reranker | `ms-marco-MiniLM-L-6-v2` | Strong cross-encoder, runs locally |
| LLM (default) | Ollama + Mistral | Fully local, zero API cost |
| LLM (optional) | OpenAI GPT-3.5-turbo | Higher accuracy, cheap |
| Orchestration | LangChain | Retrieval chains, prompt management |
| API | FastAPI | Async, SSE streaming, Swagger docs |
| UI | Streamlit | Interactive chatbot with source panel |
| Evaluation | RAGAS | Faithfulness, answer relevancy, context recall |
| Experiment tracking | Weights & Biases | Metric logging across eval runs |

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/krakshat1/rag_project.git
cd rag_project
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
# Default: runs fully local with Ollama
# Install Ollama from https://ollama.com, then:
ollama pull mistral

# 3. Build the vector database (~5 min, fetches 500 PubMed papers)
python ingest.py

# 4. Start the API
uvicorn app:app --reload --port 8000

# 5a. Use Swagger UI
#     http://localhost:8000/docs

# 5b. Or launch the Streamlit chatbot
streamlit run ui.py
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/ask` | Single-turn Q&A with citations |
| `POST` | `/ask/stream` | Same, streams tokens via SSE |
| `POST` | `/chat` | Start a new conversation session |
| `POST` | `/chat/{session_id}` | Continue a session (follow-up questions) |
| `GET` | `/sessions` | List active sessions |
| `DELETE` | `/sessions/{id}` | Delete a session |
| `GET` | `/health` | System status + feature flags |
| `GET` | `/stats` | Query count, avg latency, token usage |
| `GET` | `/docs` | Swagger UI |

**POST /chat — example multi-turn exchange:**
```
Turn 1: "What GCN architectures are used for protein-ligand binding?"
         → full answer with citations, session_id returned

Turn 2: "What datasets did they evaluate on?"   ← follow-up
         → reformulated to: "What datasets were used to evaluate GCN architectures for protein-ligand binding prediction?"
         → answer grounded in same corpus
```

**POST /ask/stream — SSE event types:**
```
data: {"type": "sources", "sources": [...], "retrieval_mode": "hybrid+rerank"}
data: {"type": "token",   "content": "Graph..."}
data: {"type": "token",   "content": " Convolutional..."}
data: {"type": "done",    "latency_ms": 1340}
```

---

## Evaluation (RAGAS)

```bash
python evaluate.py               # runs 10-question eval
python evaluate.py --log-wandb   # also logs to Weights & Biases
```

| Config | Faithfulness | Answer Relevancy | Context Recall | Context Precision |
|---|---|---|---|---|
| Dense only + Mistral (baseline) | — | — | — | — |
| Hybrid + rerank + Mistral | — | — | — | — |
| Hybrid + rerank + GPT-3.5 | — | — | — | — |

> Run `python evaluate.py` and fill in the table above.

---

## Project Structure

```
drug-discovery-rag/
├── app.py                # FastAPI server (all endpoints)
├── rag_chain.py          # Retrieval → LLM → answer pipeline
├── retriever.py          # FAISS load + dense similarity search
├── hybrid_retriever.py   # BM25 + FAISS with Reciprocal Rank Fusion
├── reranker.py           # Cross-encoder reranking
├── chat.py               # Session memory + follow-up reformulation
├── ui.py                 # Streamlit chatbot UI
├── ingest.py             # PubMed fetch → chunk → embed → index
├── pubmed_fetcher.py     # PubMed E-utilities client
├── evaluate.py           # RAGAS evaluation suite
├── config.py             # All settings (env-driven)
├── requirements.txt
└── .env.example
```

---

## Key Engineering Decisions

**Why hybrid search?**
Dense-only retrieval misses exact drug-name matches — if someone asks about "Imatinib", a semantic vector search may return related compounds instead of the exact paper. BM25 anchors the retrieval to keywords; RRF combines both ranked lists without a tuning hyperparameter.

**Why cross-encoder reranking?**
Bi-encoder embeddings (used at ANN search time) are fast but compare documents in isolation. The cross-encoder sees query and document together, giving a much stronger relevance signal. The two-stage approach keeps latency low: ANN retrieves a large candidate pool cheaply, reranker picks the best from that pool accurately.

**Why session-based reformulation?**
Follow-up questions like "what else did they find?" or "which paper covered this?" are ambiguous outside conversation context. The reformulation step uses the LLM to rewrite them as self-contained queries before retrieval — without this, follow-ups consistently retrieve wrong documents.

**Anti-hallucination via grounded prompting:**
The system prompt prohibits inventing drug names, numbers, or paper titles. It requires a PMID citation for every factual claim, and instructs the model to say "the retrieved papers do not contain sufficient information" rather than generating a plausible-sounding but unsupported answer.

---

## License

MIT

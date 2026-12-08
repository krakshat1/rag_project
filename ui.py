"""
Streamlit chatbot UI for the Drug Discovery RAG Assistant.

Requires the FastAPI server to be running:
  uvicorn app:app --reload --port 8000

Then run this UI:
  streamlit run ui.py
"""

import json
import requests
import streamlit as st

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="Drug Discovery RAG",
    page_icon="🧬",
    layout="wide",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧬 Drug Discovery RAG")
    st.caption("Answers grounded in PubMed papers")

    st.divider()

    top_k = st.slider("Papers to retrieve (top-k)", min_value=1, max_value=10, value=5)
    use_stream = st.toggle("Stream response", value=True)

    st.divider()

    if st.button("New conversation", use_container_width=True):
        st.session_state.session_id = None
        st.session_state.messages = []
        st.rerun()

    # Health status
    st.divider()
    try:
        health = requests.get(f"{API_BASE}/health", timeout=3).json()
        st.success("API connected")
        st.caption(f"**LLM:** {health.get('llm_model', '?')}")
        st.caption(f"**Chunks:** {health.get('chunks_in_db', '?'):,}")
        st.caption(f"**Hybrid search:** {'✅' if health.get('hybrid_search') else '❌'}")
        st.caption(f"**Reranking:** {'✅' if health.get('reranking') else '❌'}")
    except Exception:
        st.error("API not reachable — start the server:\n`uvicorn app:app --reload`")

    # Session info
    if st.session_state.get("session_id"):
        st.divider()
        st.caption(f"Session: `{st.session_state.session_id[:8]}…`")
        st.caption(f"Turns: {len(st.session_state.get('messages', [])) // 2}")


# ── Session init ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = None


# ── Chat history ──────────────────────────────────────────────────────────────
st.title("Drug Discovery Research Assistant")
st.caption("Ask questions about drug discovery, molecular binding, GNNs, and more.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📄 {len(msg['sources'])} sources · {msg.get('mode', '')} · {msg.get('latency_ms', 0)} ms"):
                for s in msg["sources"]:
                    score_key = "rerank_score" if "rerank_score" in s else "score"
                    st.markdown(
                        f"**[PMID:{s['pmid']}]({s['url']})** — {s['title']} ({s['year']})  \n"
                        f"Score: `{s.get(score_key, s.get('score', '?'))}`"
                    )


# ── Input ─────────────────────────────────────────────────────────────────────
prompt = st.chat_input("Ask a drug discovery question…")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        sources_placeholder = st.empty()

        if use_stream and st.session_state.session_id is None:
            # Streaming (only available for /ask/stream, not chat endpoint)
            full_text = ""
            sources = []
            mode = ""
            latency_ms = 0
            try:
                with requests.post(
                    f"{API_BASE}/ask/stream",
                    json={"question": prompt, "top_k": top_k},
                    stream=True,
                    timeout=120,
                ) as resp:
                    for line in resp.iter_lines():
                        if line and line.startswith(b"data: "):
                            event = json.loads(line[6:])
                            if event["type"] == "sources":
                                sources = event["sources"]
                                mode = event.get("retrieval_mode", "")
                            elif event["type"] == "token":
                                full_text += event["content"]
                                placeholder.markdown(full_text + "▌")
                            elif event["type"] == "done":
                                latency_ms = event.get("latency_ms", 0)
                placeholder.markdown(full_text)
            except Exception as e:
                full_text = f"Error: {e}"
                placeholder.error(full_text)

        else:
            # Non-streaming (or continuing a session)
            try:
                if st.session_state.session_id:
                    url = f"{API_BASE}/chat/{st.session_state.session_id}"
                else:
                    url = f"{API_BASE}/chat"

                with st.spinner("Thinking…"):
                    resp = requests.post(
                        url,
                        json={"question": prompt, "top_k": top_k},
                        timeout=120,
                    )
                resp.raise_for_status()
                data = resp.json()
                full_text = data["answer"]
                sources = data.get("sources", [])
                mode = "hybrid+rerank"
                latency_ms = data.get("latency_ms", 0)

                st.session_state.session_id = data.get("session_id")

                if data.get("reformulated_question") != data.get("original_question"):
                    placeholder.markdown(
                        f"*Understood as: \"{data['reformulated_question']}\"*\n\n{full_text}"
                    )
                else:
                    placeholder.markdown(full_text)

            except Exception as e:
                full_text = f"Error: {e}"
                placeholder.error(full_text)

        if sources:
            with sources_placeholder.expander(f"📄 {len(sources)} sources · {mode} · {latency_ms} ms"):
                for s in sources:
                    score = s.get("rerank_score", s.get("score", "?"))
                    st.markdown(
                        f"**[PMID:{s['pmid']}]({s['url']})** — {s['title']} ({s['year']})  \n"
                        f"Score: `{score}`"
                    )

        st.session_state.messages.append({
            "role": "assistant",
            "content": full_text,
            "sources": sources,
            "mode": mode,
            "latency_ms": latency_ms,
        })

"""Streamlit dashboard — query interface, metrics panel, ingestion."""
import streamlit as st
import requests

API_BASE = "http://localhost:8000"
QUERY_TIMEOUT = 180  # seconds — long because Mistral 7B + agent retries are slow

st.set_page_config(
    page_title="Adaptive Knowledge Copilot",
    page_icon="🧠",
    layout="wide",
)

st.title("Adaptive Knowledge Copilot")
st.caption("Multi-strategy RAG system with confidence scoring and observability")


# ---------------------------------------------------------------------------
# Sidebar — settings + ingestion + health
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Settings")
    strategy_label = st.selectbox(
        "Retrieval Strategy",
        ["Auto (Routed)", "RAG", "Hybrid", "Structured"],
        help="Auto uses the QueryClassifier + AgentLoop. Forcing a strategy bypasses both.",
    )
    strategy_map = {"Auto (Routed)": None, "RAG": "rag", "Hybrid": "hybrid", "Structured": "structured"}
    selected_strategy = strategy_map[strategy_label]

    st.divider()
    st.header("Ingest Documents")
    uploaded_file = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])
    extract_metadata = st.checkbox(
        "Extract metadata via LLM",
        value=False,
        help="Slow on local LLMs (~5s/chunk). Required only for the structured retrieval strategy. Skip for large documents.",
    )
    if uploaded_file and st.button("Ingest", use_container_width=True):
        with st.spinner("Uploading and indexing..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                data = {"extract_metadata": str(extract_metadata).lower()}
                r = requests.post(f"{API_BASE}/ingest", files=files, data=data, timeout=1800)
                if r.ok:
                    body = r.json()
                    st.success(f"Ingested {body['chunks_created']} chunks from {body['source']}")
                else:
                    st.error(f"Ingest failed: {r.status_code} — {r.text}")
            except requests.RequestException as e:
                st.error(f"Could not reach API: {e}")

    st.divider()
    st.header("Backend")
    try:
        h = requests.get(f"{API_BASE}/health", timeout=5).json()
        st.caption(f"LLM: `{h['llm_backend']}` / `{h['chat_model']}`")
        st.caption(f"Embed: `{h['embedding_model']}`")
        st.caption(f"Qdrant: `{h['qdrant_mode']}`")
    except requests.RequestException:
        st.caption(":red[API unreachable at " + API_BASE + "]")


# ---------------------------------------------------------------------------
# Main — query input + answer panel
# ---------------------------------------------------------------------------

query_text = st.text_input(
    "Ask a question about your documents",
    placeholder="What is retrieval-augmented generation?",
)

if st.button("Ask", type="primary") and query_text:
    payload: dict = {"query": query_text}
    if selected_strategy:
        payload["strategy"] = selected_strategy

    with st.spinner("Retrieving and generating..."):
        result = None
        try:
            r = requests.post(f"{API_BASE}/query", json=payload, timeout=QUERY_TIMEOUT)
            if r.ok:
                result = r.json()
            else:
                try:
                    detail = r.json().get("detail", r.text)
                except ValueError:
                    detail = r.text
                st.error(f"Query failed ({r.status_code}): {detail}")
        except requests.RequestException as e:
            st.error(f"Could not reach API: {e}")

    if result:
        # --- Top-line metrics ---
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Strategy", result["strategy_used"])
        col2.metric("Confidence", f"{result['confidence']:.3f}")
        col3.metric("Latency", f"{result['latency_ms']:.0f} ms")
        col4.metric("Retries", result["retry_count"])

        # --- Status chips ---
        chip_cols = st.columns(3)
        with chip_cols[0]:
            if result["grounded"]:
                st.success("Grounded ✓")
            else:
                st.warning("Not grounded")
        with chip_cols[1]:
            if result.get("gave_up"):
                st.error("Agent gave up")
            else:
                st.info("Agent succeeded")
        with chip_cols[2]:
            if result.get("final_query") and result["final_query"] != query_text:
                st.warning("Query was rewritten")

        # --- Answer ---
        st.subheader("Answer")
        st.write(result["answer"])

        # --- Rewritten query (if any) ---
        if result.get("final_query") and result["final_query"] != query_text:
            with st.expander("Final (rewritten) query"):
                st.code(result["final_query"])

        # --- Sources ---
        st.subheader(f"Sources ({len(result['sources'])})")
        for i, src in enumerate(result["sources"], 1):
            with st.expander(f"[{i}] {src['source']} — score {src['score']:.4f}"):
                st.text(src["text"])
                st.caption(f"chunk_id: `{src['chunk_id']}`")


# ---------------------------------------------------------------------------
# Metrics panel
# ---------------------------------------------------------------------------

with st.expander("System Metrics", expanded=False):
    if st.button("Refresh metrics"):
        st.rerun()
    try:
        m = requests.get(f"{API_BASE}/metrics", timeout=5).json()
        if m["total_queries"] == 0:
            st.info("No queries recorded yet.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total queries", m["total_queries"])
            c2.metric("Avg confidence", f"{m['avg_confidence']:.3f}")
            c3.metric("Avg latency", f"{m['avg_latency_ms']:.0f} ms")
            c4.metric("Avg retries", f"{m['avg_retry_count']:.2f}")

            c5, c6, c7 = st.columns(3)
            c5.metric("Low-confidence rate", f"{m['low_confidence_rate']:.1%}")
            c6.metric("Grounded rate", f"{m['grounded_rate']:.1%}")
            c7.metric("Gave-up rate", f"{m['gave_up_rate']:.1%}")

            st.write("Strategy breakdown:")
            st.bar_chart(m["strategy_breakdown"])
    except requests.RequestException as e:
        st.error(f"Could not load metrics: {e}")

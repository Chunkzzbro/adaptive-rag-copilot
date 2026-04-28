import streamlit as st
import requests
import json

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="Adaptive Knowledge Copilot",
    page_icon="🧠",
    layout="wide",
)

st.title("Adaptive Knowledge Copilot")
st.caption("Multi-strategy RAG system with confidence scoring and observability")

# Sidebar
with st.sidebar:
    st.header("Settings")
    strategy_override = st.selectbox(
        "Retrieval Strategy",
        ["Auto (Routed)", "RAG", "Hybrid", "Structured"],
    )
    st.divider()
    st.header("Ingest Documents")
    uploaded_file = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])
    if uploaded_file and st.button("Ingest"):
        st.info("Ingestion: coming in Phase 4")

# Main query area
query = st.text_input("Ask a question about your documents", placeholder="What is...?")

if st.button("Ask", type="primary") and query:
    strategy = None if strategy_override == "Auto (Routed)" else strategy_override.lower()
    with st.spinner("Retrieving and generating..."):
        st.info("Query pipeline: coming in Phase 4")

# Metrics panel
with st.expander("System Metrics"):
    st.info("Metrics dashboard: coming in Phase 4")

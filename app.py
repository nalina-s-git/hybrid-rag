"""Streamlit UI. Run: streamlit run app.py"""
from pathlib import Path

import streamlit as st
import yaml
from dotenv import load_dotenv

from src.embeddings.embedder import Embedder
from src.llm.gemini import GeminiLLM
from src.pipeline import answer, ingest
from src.retrieval.hybrid import Retriever
from src.retrieval.reranker import Reranker
from src.vector_db.chroma_store import ChromaStore

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


# cache: models-a ovvoru click-kum thirumba load pannaadhu
@st.cache_resource
def get_store():
    return ChromaStore(str(ROOT / config["vector_db"]["path"]), config["vector_db"]["collection"])


@st.cache_resource
def get_embedder():
    return Embedder(config["embeddings"]["model"])


@st.cache_resource
def get_reranker():
    return Reranker(config["retrieval"]["reranker_model"])


def show(message: dict):
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        for n, c in enumerate(message.get("sources", []), start=1):
            with st.expander(f"[{n}] {c['source']} - page {c['page']}"):
                st.text(c["text"])


st.title("Hybrid RAG")
st.caption("Ask questions about your PDF. Answers come with page numbers.")
store = get_store()

with st.sidebar:
    uploaded = st.file_uploader("Upload a PDF", type="pdf")
    if uploaded and st.button("Process PDF"):
        path = ROOT / "data" / Path(uploaded.name).name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(uploaded.getvalue())
        try:
            with st.spinner("Processing..."):
                count = ingest(str(path), store, get_embedder(), config)
            st.success(f"{count} chunks saved.")
        except Exception as e:
            st.error(f"Could not process this PDF: {e}")

    mode = st.selectbox("Search mode", ["hybrid", "naive"])
    saved = sorted({c["source"] for c in store.all_chunks()})
    st.write("Searching in:", ", ".join(saved) if saved else "no PDF yet")

history = st.session_state.setdefault("history", [])
for message in history:
    show(message)

question = st.chat_input("Ask a question")
if question:
    history.append({"role": "user", "text": question})
    show(history[-1])
    try:
        with st.spinner("Searching and answering..."):
            cfg = config["retrieval"]
            reranker = get_reranker() if mode == "hybrid" and cfg["rerank"] else None
            retriever = Retriever(store, get_embedder(), cfg, reranker)
            text, sources = answer(question, retriever, GeminiLLM(config["llm"]["model"]), mode)
        history.append({"role": "assistant", "text": text, "sources": sources})
    except Exception as e:
        history.append({"role": "assistant", "text": f"Error: {e}"})
    show(history[-1])
"""Usage:
    python main.py ingest data/myfile.pdf
    python main.py ask "your question"
    python main.py ask "your question" --mode naive
"""
import argparse
import logging
from pathlib import Path

import yaml
from dotenv import load_dotenv

from src.embeddings.embedder import Embedder
from src.llm.gemini import GeminiLLM
from src.pipeline import answer, ingest
from src.retrieval.hybrid import Retriever
from src.retrieval.reranker import Reranker
from src.vector_db.chroma_store import ChromaStore

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Hybrid RAG")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest").add_argument("pdf")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--mode", choices=["hybrid", "naive"], default="hybrid")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    log = logging.getLogger("rag")
    log.setLevel(logging.INFO)
    log.addHandler(logging.FileHandler(ROOT / "logs" / "app.log", encoding="utf-8"))

    store = ChromaStore(str(ROOT / config["vector_db"]["path"]), config["vector_db"]["collection"])
    embedder = Embedder(config["embeddings"]["model"])

    if args.command == "ingest":
        count = ingest(args.pdf, store, embedder, config)
        log.info("ingested %s: %d chunks", args.pdf, count)
        print(f"Done: {count} chunks saved.")
        return

    cfg = config["retrieval"]
    use_rerank = args.mode == "hybrid" and cfg["rerank"]
    reranker = Reranker(cfg["reranker_model"]) if use_rerank else None
    retriever = Retriever(store, embedder, cfg, reranker)
    text, chunks = answer(args.question, retriever, GeminiLLM(config["llm"]["model"]), args.mode)
    log.info("question=%r mode=%s chunks=%s", args.question, args.mode, [c["id"] for c in chunks])
    print("\n" + text + "\n\nSources:")
    for n, c in enumerate(chunks, start=1):
        print(f"  [{n}] {c['source']} - page {c['page']}")


if __name__ == "__main__":
    main()

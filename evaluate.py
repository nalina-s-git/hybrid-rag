"""Hybrid vs Naive: correct page top results-la varudha-nu score. Gemini thevai illa."""
from pathlib import Path

import yaml

from src.embeddings.embedder import Embedder
from src.retrieval.hybrid import Retriever
from src.retrieval.reranker import Reranker
from src.vector_db.chroma_store import ChromaStore

# (question, correct pages)
QUESTIONS = [
    ("How can I automate code deployment?", {6, 13}),
    ("What should I do if the AI's first answer is not good?", {20}),
    ("Why should I tell the AI to act as an expert?", {2}),
    ("How can I say no to a meeting invite without being rude?", {8, 16}),
    ("How do I help a non-technical person delete browser cookies?", {7, 15}),
    ("SQL query for customers who live in California", {7}),
    ("What is the difference between TCP and UDP?", {8, 15}),
    ("How can staff spot scam emails?", {5, 11}),
    ("How do I stop shoppers from leaving without buying?", {9, 17, 18}),
    ("Is it safe to type confidential data into an AI tool?", {20}),
    ("GDPR rules for a small online shop", {5, 11}),
    ("What goes into an AML compliance program?", {7, 15}),
    ("Explain the 50/30/20 rule", {8, 16}),
    ("What are the steps of the IBR approach?", {9, 18}),
    ("What is an LBO?", {6, 13}),
    ("How do two business partners keep shared secrets safe legally?", {9, 18}),
    ("My cat seems sick, what should I look for?", {7, 14}),
    ("Why does the ground shake and volcanoes erupt?", {7, 14}),
    ("How can I calm my nerves before a talk?", {7, 15}),
    ("Which graph should I use for monthly sales?", {9, 17}),
    ]


def main():
    root = Path(__file__).resolve().parent
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    cfg = config["retrieval"]
    store = ChromaStore(str(root / config["vector_db"]["path"]), config["vector_db"]["collection"])
    embedder = Embedder(config["embeddings"]["model"])
    systems = {
        "naive": (Retriever(store, embedder, cfg), "naive"),
        "hybrid": (Retriever(store, embedder, cfg), "hybrid"),
        "hybrid+rerank": (Retriever(store, embedder, cfg, Reranker(cfg["reranker_model"])), "hybrid"),
    }
    results = {}
    for name, (retriever, mode) in systems.items():
        print(f"\n== {name} ==")
        ranks = []
        for question, pages in QUESTIONS:
            found = [c["page"] for c in retriever.retrieve(question, mode)]
            rank = next((i for i, p in enumerate(found, 1) if p in pages), 0)
            ranks.append(rank)
            print(f"{'OK  ' if rank else 'MISS'} rank={rank} pages={found} | {question}")
        results[name] = ranks

    total = len(QUESTIONS)
    print(f"\n{'System':<15}{'Top-' + str(cfg['final_top_k']):<8}{'Rank-1':<8}MRR")
    for name, ranks in results.items():
        hits = sum(r > 0 for r in ranks)
        first = sum(r == 1 for r in ranks)
        mrr = sum(1 / r for r in ranks if r) / total
        print(f"{name:<15}{f'{hits}/{total}':<8}{f'{first}/{total}':<8}{mrr:.2f}")


if __name__ == "__main__":
    main()
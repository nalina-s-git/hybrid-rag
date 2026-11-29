"""Hybrid retrieval: vector + BM25 -> RRF -> rerank."""
from src.retrieval.bm25 import BM25
from src.retrieval.fusion import reciprocal_rank_fusion


class Retriever:
    def __init__(self, store, embedder, config: dict, reranker=None):
        self.store, self.embedder = store, embedder
        self.config, self.reranker = config, reranker
        self.bm25 = BM25(store.all_chunks())

    def retrieve(self, query: str, mode: str = "hybrid") -> list[dict]:
        cfg = self.config
        if not self.bm25.chunks:
            return []
        vector = self.store.search(self.embedder.embed([query])[0], cfg["vector_top_k"])
        if mode == "naive":
            return vector[:cfg["final_top_k"]]
        keyword = self.bm25.search(query, cfg["bm25_top_k"])
        merged = reciprocal_rank_fusion([vector, keyword], cfg["rrf_k"])
        if self.reranker:
            return self.reranker.rerank(query, merged, cfg["final_top_k"])
        return merged[:cfg["final_top_k"]]

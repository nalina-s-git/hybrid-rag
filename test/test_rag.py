"""Model download, API key illama odura tests (fake embedder, store, LLM)."""
from reportlab.pdfgen import canvas

from src.chunking.recursive import split_text
from src.pipeline import answer, ingest
from src.retrieval.bm25 import BM25
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.hybrid import Retriever

CONFIG = {
    "chunking": {"chunk_size": 200, "chunk_overlap": 40},
    "retrieval": {"vector_top_k": 2, "bm25_top_k": 2, "rrf_k": 60, "final_top_k": 2},
}


class FakeEmbedder:
    def embed(self, texts):
        return [[float(len(t))] for t in texts]


class FakeStore:
    def __init__(self):
        self.chunks = []

    def replace(self, source, chunks, embeddings):
        assert len(chunks) == len(embeddings)
        self.chunks = [c for c in self.chunks if c["source"] != source] + chunks

    def search(self, embedding, top_k):
        return self.chunks[:top_k]

    def all_chunks(self):
        return self.chunks


class FakeLLM:
    def generate(self, prompt):
        self.prompt = prompt
        return "ok"


def test_chunks_respect_size_and_keep_all_words():
    words = [f"w{i}" for i in range(500)]
    chunks = split_text(" ".join(words), 100, 20)
    assert all(len(c) <= 100 for c in chunks)
    assert set(words) <= set(" ".join(chunks).split())


def test_long_word_is_cut():
    assert [len(c) for c in split_text("x" * 250, 100, 0)] == [100, 100, 50]


def test_bm25_finds_exact_code():
    docs = [{"id": "a", "text": "Error code E-4021: Payment timeout"},
            {"id": "b", "text": "Error code E-5000: Server failure"}]
    assert BM25(docs).search("what is E-4021", 1)[0]["id"] == "a"
    assert BM25(docs).search("banana", 2) == []


def test_rrf_prefers_chunk_found_by_both():
    a, b, c = {"id": "a"}, {"id": "b"}, {"id": "c"}
    assert reciprocal_rank_fusion([[a, b], [c, b]])[0] == b


def test_end_to_end(tmp_path):
    pdf = tmp_path / "errors.pdf"
    page = canvas.Canvas(str(pdf))
    page.drawString(50, 800, "General introduction to the payment system.")
    page.showPage()
    page.drawString(50, 800, "Refunds take five working days.")
    page.showPage()
    page.drawString(50, 800, "Error code E-4021 means payment timeout.")
    page.save()

    store, llm = FakeStore(), FakeLLM()
    assert ingest(str(pdf), store, FakeEmbedder(), CONFIG) == 3
    assert ingest(str(pdf), store, FakeEmbedder(), CONFIG) == 3
    assert len(store.chunks) == 3  # duplicate aagala

    retriever = Retriever(store, FakeEmbedder(), CONFIG["retrieval"])
    naive = retriever.retrieve("E-4021", "naive")
    assert all(c["page"] != 3 for c in naive)
    text, chunks = answer("E-4021", retriever, llm)
    assert text == "ok"
    assert any(c["page"] == 3 for c in chunks)
    assert "E-4021" in llm.prompt

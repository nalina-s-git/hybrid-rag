"""Ella steps-um ingadhaan connect aagudhu."""
from src.chunking.recursive import chunk_pages
from src.ingestion.pdf_loader import load_pdf
from src.prompts.rag_prompt import build_prompt


def ingest(pdf_path: str, store, embedder, config: dict) -> int:
    pages = load_pdf(pdf_path)
    cfg = config["chunking"]
    chunks = chunk_pages(pages, cfg["chunk_size"], cfg["chunk_overlap"])
    vectors = embedder.embed([c["text"] for c in chunks])
    store.replace(pages[0]["source"], chunks, vectors)
    return len(chunks)


def answer(question: str, retriever, llm, mode: str = "hybrid") -> tuple[str, list[dict]]:
    chunks = retriever.retrieve(question, mode)
    if not chunks:
        return "Mudhalla oru PDF ingest pannunga.", []
    return llm.generate(build_prompt(question, chunks)), chunks

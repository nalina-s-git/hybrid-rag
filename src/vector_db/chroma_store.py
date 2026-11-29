"""Step 5 and 8: chunks + embeddings + metadata-a ChromaDB-la save pannum."""


class ChromaStore:
    def __init__(self, path: str, collection: str):
        import chromadb

        client = chromadb.PersistentClient(path=path)
        self.collection = client.get_or_create_collection(
            collection, metadata={"hnsw:space": "cosine"}
        )

    def replace(self, source: str, chunks: list[dict], embeddings: list[list[float]]):
        # same file-a thirumba ingest panna pazhaya chunks poidum
        self.collection.delete(where={"source": source})
        for start in range(0, len(chunks), 1000):
            batch = chunks[start:start + 1000]
            self.collection.upsert(
                ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                metadatas=[{"source": c["source"], "page": c["page"]} for c in batch],
                embeddings=embeddings[start:start + 1000],
            )

    def search(self, embedding: list[float], top_k: int) -> list[dict]:
        res = self.collection.query(query_embeddings=[embedding], n_results=top_k)
        return [
            {"id": i, "text": d, **m}
            for i, d, m in zip(res["ids"][0], res["documents"][0], res["metadatas"][0])
        ]

    def all_chunks(self) -> list[dict]:
        res = self.collection.get(include=["documents", "metadatas"])
        return [
            {"id": i, "text": d, **m}
            for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])
        ]

# Hybrid RAG

PDF -> chunks -> embeddings + ChromaDB. Question -> vector search + BM25 -> RRF -> rerank -> Gemini answer.

## Setup (Windows)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Mac/Linux: `source .venv/bin/activate`

Add your `GEMINI_API_KEY` to the `.env` file.

## Run
```
python main.py ingest data/myfile.pdf
python main.py ask "your question"
python main.py ask "your question" --mode naive
```
The first run downloads the embedding and reranker models (internet required).

## Test
```
pytest test -q
```

## Results
Retrieval evaluation on one 21-page PDF, 20 questions, page-level scoring, top 4 chunks.

| System | Top-4 | Rank-1 | MRR |
|---|---|---|---|
| Naive (vector) | 19/20 | 15/20 | 0.83 |
| Hybrid (vector + BM25) | 19/20 | 17/20 | 0.90 |
| Hybrid + rerank | 19/20 | 18/20 | 0.93 |

The first 10 questions were used to find a BM25 issue (stopwords).
On 10 new questions, Hybrid + rerank scored 10/10 at rank 1 (Naive: 7/10).

Limitations: small test set, single document, answer quality not measured.

## Next
- FastAPI (`src/api`) and Streamlit UI
- Larger test set with more documents
"""Reciprocal Rank Fusion: score = sum of 1 / (k + rank).

Vector score-um BM25 score-um vera vera scale, adhanaala rank mattum use pannurom.
"""


def reciprocal_rank_fusion(result_lists: list[list[dict]], k: int = 60) -> list[dict]:
    scores, items = {}, {}
    for results in result_lists:
        for rank, chunk in enumerate(results, start=1):
            scores[chunk["id"]] = scores.get(chunk["id"], 0.0) + 1 / (k + rank)
            items[chunk["id"]] = chunk
    return [items[i] for i in sorted(scores, key=scores.get, reverse=True)]

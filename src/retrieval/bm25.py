"""BM25 keyword search (library illama, interview-la explain panna easy)."""
import math
import re
from collections import Counter

STOPWORDS = set(
    "a an and are as at be by can do does for from how i if in into is it me my of on or "
    "should so that the their them this to what when which who why will with without you your".split()
)


def tokenize(text: str) -> list[str]:
    # "E-4021" maari codes ore token-a irukkum (English text-ku)
    words = re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.lower())
    return [w for w in words if w not in STOPWORDS]


class BM25:
    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.docs = [Counter(tokenize(c["text"])) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / len(chunks) if chunks else 0
        df = Counter(term for d in self.docs for term in d)
        n = len(chunks)
        # rare word-ku adhiga weight
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, top_k: int) -> list[dict]:
        terms = tokenize(query)
        scored = []
        for chunk, doc, length in zip(self.chunks, self.docs, self.lengths):
            score = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    norm = self.k1 * (1 - self.b + self.b * length / self.avg_len)
                    score += self.idf[t] * tf * (self.k1 + 1) / (tf + norm)
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [chunk for _, chunk in scored[:top_k]]
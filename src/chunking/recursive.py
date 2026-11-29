"""Step 3: Recursive chunking + metadata.

Mudhalla paragraph-la pirikkum; chunk perusa irundha line, sentence, word-nu keezha pogum.
"""

SEPARATORS = ["\n\n", "\n", ". ", " "]


def _split(text: str, size: int, separators: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    if not separators:
        return [text[i:i + size] for i in range(0, len(text), size)]
    sep, rest = separators[0], separators[1:]
    parts = text.split(sep)
    pieces = []
    for i, part in enumerate(parts):
        if i < len(parts) - 1:
            part += sep  # separator-a thirumba serkkurom
        if part:
            pieces.extend(_split(part, size, rest))
    return pieces


def split_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap 0-ku mela, chunk_size-ku keezha irukkanum")
    chunks, current = [], []
    length = 0
    for piece in _split(text, chunk_size, SEPARATORS):
        if current and length + len(piece) > chunk_size:
            chunks.append("".join(current).strip())
            # kadaisi pieces-a overlap-a vechukkurom
            while current and (length > overlap or length + len(piece) > chunk_size):
                length -= len(current.pop(0))
        current.append(piece)
        length += len(piece)
    if current:
        chunks.append("".join(current).strip())
    return [c for c in chunks if c]


def chunk_pages(pages: list[dict], chunk_size: int, overlap: int) -> list[dict]:
    chunks = []
    for page in pages:
        for i, text in enumerate(split_text(page["text"], chunk_size, overlap)):
            chunks.append({
                "id": f"{page['source']}-p{page['page']}-c{i}",
                "text": text,
                "source": page["source"],
                "page": page["page"],
            })
    return chunks

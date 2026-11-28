"""Page-aware chunking: chunks never span pages, so every chunk maps to exactly one page
and citations can point at a real page number instead of a guess."""

import re
from dataclasses import dataclass

from app.services.pdf_validation import PageText

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class TextChunk:
    page: int
    index: int  # position within the page
    text: str


def chunk_pages(pages: list[PageText], size: int = 1000, overlap: int = 150) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    for page in pages:
        for i, text in enumerate(_split(page.text, size, overlap)):
            chunks.append(TextChunk(page=page.page, index=i, text=text))
    return chunks


def _split(text: str, size: int, overlap: int) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    # Units are capped below `size` so the overlap from the previous chunk always fits.
    limit = max(size - overlap, size // 2)
    pieces = [p.strip() for p in text.split("\n\n") if p.strip()]
    units: list[str] = []
    for piece in pieces:
        if len(piece) <= limit:
            units.append(piece)
            continue
        for sentence in _SENTENCE_END.split(piece):
            units.extend(_hard_wrap(sentence, limit))

    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}" if current else unit
        if len(candidate) <= size:
            current = candidate
            continue
        chunks.append(current)
        current = f"{_tail(current, overlap)} {unit}".strip()
        if len(current) > size:
            current = unit
    if current:
        chunks.append(current)
    return chunks


def _hard_wrap(text: str, size: int) -> list[str]:
    """Split a single over-long sentence on word boundaries."""
    out, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > size:
            out.append(line)
            line = word
        else:
            line = f"{line} {word}" if line else word
    if line:
        out.append(line)
    return out


def _tail(text: str, overlap: int) -> str:
    if overlap <= 0 or len(text) <= overlap:
        return ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1 :] if space != -1 else tail

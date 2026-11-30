"""Split page texts into overlapping chunks on paragraph and sentence boundaries (pure)."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class Piece:
    page: int
    text: str


def chunk_pages(pages: Iterable[str], *, size: int = 1200, overlap: int = 150) -> Iterator[Piece]:
    """Yield chunks of at most ``size`` characters, each starting with ``overlap`` characters of the previous one
    (same page only). Pages are numbered from 1, so citations can point at them."""
    if not 0 <= overlap < size:
        raise ValueError("need 0 <= overlap < size")
    for number, page in enumerate(pages, start=1):
        units = [
            u
            for paragraph in re.split(r"\n\s*\n", page)
            for u in SENTENCE_END.split(paragraph.strip())
            if u
        ]
        current = ""
        for raw in units:
            unit = raw
            while len(unit) > size:  # a single very long sentence: hard split
                head, unit = unit[:size], unit[size:]
                if current:
                    yield Piece(number, current)
                yield Piece(number, head)
                current = head[-overlap:] if overlap else ""
            candidate = f"{current} {unit}".strip()
            if len(candidate) > size and current:
                yield Piece(number, current)
                tail = current[-overlap:] if overlap else ""
                candidate = f"{tail} {unit}".strip()
            current = candidate
        if current:
            yield Piece(number, current)

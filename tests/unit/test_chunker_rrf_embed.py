from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from sk_ai_rag.ingest.chunker import chunk_pages
from sk_ai_rag.ingest.embed import HashEmbedder, make_embedder
from sk_ai_rag.ingest.extract import UnsupportedFileError, pages_of
from sk_ai_rag.search.rrf import fuse


def test_chunks_keep_their_page_and_size() -> None:
    pages = ["First sentence. " * 50, "Second page here."]
    pieces = list(chunk_pages(pages, size=200, overlap=20))
    assert {p.page for p in pieces} == {1, 2}
    assert all(len(p.text) <= 200 for p in pieces)


@given(st.text(min_size=0, max_size=3000), st.integers(100, 800))
def test_chunks_never_exceed_the_size(text: str, size: int) -> None:
    assert all(len(p.text) <= size for p in chunk_pages([text], size=size, overlap=size // 10))


def test_bad_overlap() -> None:
    with pytest.raises(ValueError, match="overlap"):
        list(chunk_pages(["x"], size=10, overlap=10))


def test_rrf_rewards_agreement() -> None:
    assert fuse([[1, 2, 3], [3, 1, 4]])[:2] == [1, 3]
    assert fuse([[1, 2], [2, 1]], limit=1) == [1]
    assert fuse([]) == []


def test_hash_embeddings_are_normalised_and_similarity_follows_wording() -> None:
    embedder = HashEmbedder(64)
    a, b, c = embedder.embed(
        ["refund within 30 days", "refund within thirty days", "kubernetes ingress"],
        input_type="document",
    )

    def dot(x: list[float], y: list[float]) -> float:
        return sum(i * j for i, j in zip(x, y, strict=True))

    assert abs(dot(a, a) - 1.0) < 1e-9
    assert dot(a, b) > dot(a, c)
    assert isinstance(make_embedder("hash", "", 16), HashEmbedder)


def test_extract_text_and_refuse_others() -> None:
    assert pages_of("notes.md", b"hello") == ["hello"]
    with pytest.raises(UnsupportedFileError):
        pages_of("image.png", b"...")

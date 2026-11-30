"""The embedder port and its adapters. Anthropic has no embeddings endpoint: real runs use Voyage AI (or a local
fastembed model); tests and ci use a deterministic hashing embedder (no network, no model download)."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from itertools import pairwise
from typing import Literal, Protocol

InputType = Literal["document", "query"]


class Embedder(Protocol):
    dim: int

    def embed(self, texts: Sequence[str], *, input_type: InputType) -> list[list[float]]: ...


class HashEmbedder:
    """Feature hashing of word unigrams and bigrams into ``dim`` buckets, L2-normalised. Similar wording gives
    similar vectors, which is enough to exercise retrieval in tests."""

    def __init__(self, dim: int) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str], *, input_type: InputType) -> list[list[float]]:  # noqa: ARG002
        return [self._one(text) for text in texts]

    def _one(self, text: str) -> list[float]:
        words = re.findall(r"\w+", text.lower())
        vector = [0.0] * self.dim
        for feature in words + [f"{a} {b}" for a, b in pairwise(words)]:
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            vector[bucket] += 1.0 if digest[4] % 2 else -1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


class VoyageEmbedder:
    def __init__(self, model: str, dim: int) -> None:
        import voyageai  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        self.dim = dim
        self.model = model
        self._client = voyageai.Client()  # reads VOYAGE_API_KEY

    def embed(self, texts: Sequence[str], *, input_type: InputType) -> list[list[float]]:
        result = self._client.embed(
            list(texts), model=self.model, input_type=input_type, output_dimension=self.dim
        )
        return [list(map(float, e)) for e in result.embeddings]


class LocalEmbedder:
    """fastembed (ONNX) on the machine; install the optional extra: `uv sync --extra local`."""

    def __init__(self, model: str, dim: int) -> None:
        from fastembed import TextEmbedding  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        self.dim = dim
        self._model = TextEmbedding(model_name=model)

    def embed(self, texts: Sequence[str], *, input_type: InputType) -> list[list[float]]:  # noqa: ARG002
        vectors = [list(map(float, v)) for v in self._model.embed(list(texts))]
        return [(v + [0.0] * self.dim)[: self.dim] for v in vectors]  # pad to the column size


def make_embedder(kind: str, model: str, dim: int) -> Embedder:
    if kind == "voyage":
        return VoyageEmbedder(model, dim)
    if kind == "local":
        return LocalEmbedder(model, dim)
    return HashEmbedder(dim)

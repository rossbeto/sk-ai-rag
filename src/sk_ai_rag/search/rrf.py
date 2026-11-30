"""Reciprocal rank fusion (pure): merge ranked id lists without comparing their scores."""

from __future__ import annotations

from collections.abc import Hashable, Sequence


def fuse[K: Hashable](
    rankings: Sequence[Sequence[K]], *, k: int = 60, limit: int | None = None
) -> list[K]:
    """score(id) = Σ 1 / (k + rank); ties keep the first ranking's order."""
    scores: dict[K, float] = {}
    first_seen: dict[K, int] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(item, len(first_seen))
    ordered = sorted(scores, key=lambda item: (-scores[item], first_seen[item]))
    return ordered[:limit] if limit is not None else ordered

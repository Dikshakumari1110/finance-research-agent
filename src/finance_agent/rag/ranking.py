"""Vector-math helpers: cosine similarity and Maximal Marginal Relevance."""

from __future__ import annotations

import math
from collections.abc import Sequence


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two equal-length vectors (0.0 if either is all zeros)."""
    if len(a) != len(b):
        raise ValueError(f"Vector dimensions differ: {len(a)} != {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def maximal_marginal_relevance(
    query_vector: Sequence[float],
    candidate_vectors: Sequence[Sequence[float]],
    *,
    k: int,
    lambda_mult: float = 0.7,
) -> list[int]:
    """Select ``k`` candidate indices balancing relevance and diversity.

    ``lambda_mult = 1`` is pure relevance ranking; ``0`` is maximum diversity.
    Prevents the context window from filling up with near-duplicate chunks
    (e.g. the same risk factor repeated in a 10-K and a 10-Q).
    """
    if not candidate_vectors or k <= 0:
        return []
    relevance = [cosine_similarity(query_vector, vector) for vector in candidate_vectors]
    selected: list[int] = [max(range(len(candidate_vectors)), key=relevance.__getitem__)]

    while len(selected) < min(k, len(candidate_vectors)):
        best_index, best_score = -1, -math.inf
        for index, vector in enumerate(candidate_vectors):
            if index in selected:
                continue
            redundancy = max(
                cosine_similarity(vector, candidate_vectors[chosen]) for chosen in selected
            )
            score = lambda_mult * relevance[index] - (1 - lambda_mult) * redundancy
            if score > best_score:
                best_index, best_score = index, score
        selected.append(best_index)
    return selected

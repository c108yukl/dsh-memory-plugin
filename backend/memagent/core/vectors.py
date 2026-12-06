"""向量工具：自写余弦相似度与本地哈希嵌入（无第三方依赖）。"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from functools import partial
from operator import itemgetter, mul


try:
    dot_product = math.sumprod
except AttributeError:  # Python 3.10 和 3.11
    def dot_product(a, b):
        return sum(map(mul, a, b))


def _finite_vector(values: Iterable[float] | None) -> list[float] | None:
    """Convert a vector to finite floats, returning ``None`` for bad input.

    Embeddings can come from a local model, a remote provider, or an old database
    row. Keeping this check in the pure core prevents one malformed vector from
    poisoning ranking, caches, or serialized output.
    """
    if values is None:
        return None
    if isinstance(values, (str, bytes, bytearray)):
        return None
    try:
        result = [float(value) for value in values]
    except (TypeError, ValueError, OverflowError):
        return None
    if not result or not all(math.isfinite(value) for value in result):
        return None
    return result


def vector_norm(values: Iterable[float] | None) -> float:
    """Return a finite Euclidean norm, or ``0.0`` for an invalid vector."""
    vector = _finite_vector(values)
    if vector is None:
        return 0.0
    norm = math.hypot(*vector)
    return norm if math.isfinite(norm) and norm > 0.0 else 0.0


def unit_vector(values: Iterable[float] | None) -> list[float] | None:
    """Normalize once for repeated cosine comparisons, including extreme magnitudes."""
    vector = _finite_vector(values)
    if vector is None:
        return None
    scale = max(abs(min(vector)), abs(max(vector)))
    if scale == 0.0:
        return None
    scaled = [value / scale for value in vector]
    norm = math.sqrt(dot_product(scaled, scaled))
    return [value / norm for value in scaled]


def query_dot_product(query: list[float]):
    """Prepare the exact dot product for repeated comparisons with equal-length vectors."""
    indices = [i for i, weight in enumerate(query) if weight]
    if len(indices) == 1:
        i, = indices
        weight = query[i]
        return lambda vector: weight * vector[i]
    if indices and len(indices) * 4 <= len(query):
        weights = [query[i] for i in indices]
        take = itemgetter(*indices)
        return lambda vector: dot_product(weights, take(vector))
    return partial(dot_product, query)


def cosine(a: Iterable[float] | None, b: Iterable[float] | None) -> float:
    """Return a bounded cosine similarity for two finite, equal-length vectors."""
    left = unit_vector(a)
    right = unit_vector(b)
    if left is None or right is None or len(left) != len(right):
        return 0.0
    score = dot_product(left, right)
    return max(-1.0, min(1.0, score))


def hash_embed(text: str, dim: int = 64) -> list[float]:
    """本地哈希嵌入：字符二元组哈希到向量桶（有符号），无模型也可用。"""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
        raise ValueError("dim must be a positive integer")
    vec = [0.0] * dim
    text = text.lower()
    grams = [text[i:i + 2] for i in range(len(text) - 1)] + [text]
    for gram in grams:
        h = int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if (h >> 16) % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]

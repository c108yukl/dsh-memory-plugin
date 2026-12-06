"""巩固聚类（E5）：并查集连通分量——相似度 ≥ 阈值即连边，同传递闭包归一簇。

E5 前是贪心锚点聚类：锚点与其相似者成簇，传递相似不传递归属（A~B、B~C 而 A≁C
时 C 会落单）。连通分量按传递闭包归簇，语义更稳；代价是簇可能变大——超
CONSOLIDATE_MAX_CLUSTER 时退回锚点切分（锚点 + 与锚点相似者成组、组员数封顶），
防传递链把整夜记忆并成一簇。两两余弦仍需 O(n²) 次预计算（数据量小可接受），
但只计算同维向量之间的必要比较，且每条向量只归一化一次。
"""
from __future__ import annotations

from collections import defaultdict

from memagent.core.domain import EpisodicMemory
from memagent.core.vectors import dot_product, unit_vector


class _DSU:
    """并查集：路径减半 + 按大小合并，均摊近 O(1) 单次查并。"""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]  # 路径减半
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def _split_oversized(members: list[int], vectors: list[list[float]],
                     min_similarity: float, max_size: int) -> list[list[int]]:
    """按原顺序，以第一个可用成员为锚点切分超限分量。"""
    groups: list[list[int]] = []
    used: set[int] = set()
    for index, anchor in enumerate(members):
        if anchor in used:
            continue
        group = [anchor]
        used.add(anchor)
        for other in members[index + 1:]:
            if len(group) == max_size:
                break
            if other in used:
                continue
            if dot_product(vectors[anchor], vectors[other]) >= min_similarity:
                group.append(other)
                used.add(other)
        groups.append(group)
    return groups


def cluster_episodes(episodes: list[EpisodicMemory], *, min_similarity: float,
                     max_size: int) -> list[list[EpisodicMemory]]:
    """余弦相似度达到阈值的事件归入同一个连通分量。

    簇内成员保持传入顺序（调用方 job 已按唤醒度降序稳定排序——高唤醒者优先
    成为簇代表被保留原文）；无嵌入者不连边、自成单簇。"""
    if max_size < 1:
        raise ValueError("max_size must be positive")
    vectors = [unit_vector(episode.embedding) or [] for episode in episodes]
    dsu = _DSU(len(episodes))
    same_dimension: dict[int, list[int]] = defaultdict(list)
    for index, vector in enumerate(vectors):
        if not vector:
            continue
        peers = same_dimension[len(vector)]
        for other in peers:
            if dsu.find(index) != dsu.find(other) and dot_product(vector, vectors[other]) >= min_similarity:
                dsu.union(index, other)
        peers.append(index)

    components: dict[int, list[int]] = {}
    for index in range(len(episodes)):
        components.setdefault(dsu.find(index), []).append(index)

    clusters: list[list[EpisodicMemory]] = []
    for members in components.values():
        groups = (_split_oversized(members, vectors, min_similarity, max_size)
                  if len(members) > max_size else [members])
        clusters.extend([episodes[index] for index in group] for group in groups)
    return clusters

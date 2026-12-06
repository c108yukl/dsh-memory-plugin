"""文本处理：中文 2-gram 分词（让 FTS5 对中文真正可用）。

FTS5 默认按空白切 token，中文整句会变成单个 token，关键词检索完全失效。
把文本切成字符二元组空格连接后建索引/查询，"部署" 就能命中 "项目部署文档"。
"""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator


def bigram(text: str) -> str:
    """字符二元组分词：保留原文整词 + 全部 2-gram，空格连接。"""
    text = " ".join(text.split())
    if not text:
        return ""
    grams = [text[i:i + 2] for i in range(len(text) - 1)] + [text]
    return " ".join(g for g in grams if g.strip())


class SubstringMatcher:
    """Aho–Corasick matcher for exact, overlapping Unicode substrings."""

    def __init__(self, patterns: Iterable[str]):
        self._children: list[dict[str, int]] = [{}]
        self._pattern = [""]
        for pattern in patterns:
            if not pattern:
                continue
            state = 0
            for char in pattern:
                child = self._children[state].get(char)
                if child is None:
                    child = len(self._children)
                    self._children[state][char] = child
                    self._children.append({})
                    self._pattern.append("")
                state = child
            self._pattern[state] = pattern

        self._failure = [0] * len(self._children)
        self._suffix = [0] * len(self._children)
        queue = deque(self._children[0].values())
        while queue:
            state = queue.popleft()
            for char, child in self._children[state].items():
                fallback = self._advance(self._failure[state], char)
                self._failure[child] = fallback
                self._suffix[child] = fallback if self._pattern[fallback] else self._suffix[fallback]
                queue.append(child)

    def _advance(self, state: int, char: str) -> int:
        while state and char not in self._children[state]:
            state = self._failure[state]
        return self._children[state].get(char, 0)

    def matches(self, text: str) -> Iterator[str]:
        state = 0
        for char in text:
            state = self._advance(state, char)
            if self._pattern[state]:
                yield self._pattern[state]
            suffix = self._suffix[state]
            while suffix:
                yield self._pattern[suffix]
                suffix = self._suffix[suffix]

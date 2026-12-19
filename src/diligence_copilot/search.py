"""Hybrid search over the filings: keywords and meaning, merged, then reranked.

Keywords find exact terms ("Section 232", "H20"). Embeddings find the same idea in other words. Their
scores are on different scales, so the two lists are merged by rank (reciprocal rank fusion). A
cross-encoder then reads the best candidates next to the question and puts them in final order.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from .compare import split_sentences
from .filing import Block

Mode = Literal["keyword", "meaning", "hybrid", "reranked"]

PASSAGE_WORDS = 160  # fits the embedding model's 256-token window
TABLE_ROWS = 14
CANDIDATES = 30
_RRF_K = 60  # the value from the original paper (Cormack et al., 2009)
_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
_ENDINGS = (
    ("ments", ""),
    ("ment", ""),
    ("ees", ""),
    ("ee", ""),
    ("ies", "y"),
    ("ied", "y"),
    ("ing", ""),
    ("ed", ""),
    ("es", ""),
    ("ss", "ss"),
    ("s", ""),
    ("e", ""),
)
_YEAR_PHRASE = re.compile(
    r"\b(?:(?:at|by|in|during|for|of|as of)\s+)?(?:the\s+end\s+of\s+)?(?:fiscal\s+)?(?:year\s+)?(20\d\d)\b",
    re.I,
)
_STOP = frozenset(
    {
        *("a", "an", "and", "any", "are", "as", "at", "be", "by", "did", "do", "does", "for", "from"),
        *("has", "have", "how", "in", "is", "it", "its", "of", "on", "or", "our", "that", "the", "their"),
        *("this", "to", "was", "we", "were", "what", "when", "which", "who", "will", "with"),
    }
)


@dataclass(frozen=True)
class Passage:
    """A stretch of one filing. ``lines`` are its sentences, or its rows if it is a table."""

    id: int
    year: int
    section: str
    heading: str
    is_table: bool
    lines: tuple[str, ...]

    @property
    def text(self) -> str:
        return ("\n" if self.is_table else " ").join(self.lines)

    @property
    def searchable(self) -> str:
        return f"{self.heading}\n{self.text}" if self.heading else self.text


class SearchModels(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...
    def rerank(self, query: str, texts: Sequence[str]) -> np.ndarray: ...


def make_passages(blocks: Sequence[Block], year: int, first_id: int = 0) -> list[Passage]:
    passages: list[Passage] = []

    def add(block: Block, lines: list[str], heading: str | None = None) -> None:
        if lines:
            title = block.heading if heading is None else heading
            passages.append(
                Passage(
                    first_id + len(passages), year, block.section, title, block.kind == "table", tuple(lines)
                )
            )

    pending: list[str] = []
    owner: Block | None = None
    previous_text = ""
    for block in blocks:
        if block.kind == "table":
            if owner:
                add(owner, pending)
            pending, owner = [], None
            rows = block.text.split("\n")
            # The line above a table usually says what it shows and in which units.
            title = " ".join(part for part in (block.heading, previous_text[-200:]) if part)
            header = rows[:2] if len(rows) > TABLE_ROWS else []
            add(block, rows[:TABLE_ROWS], title)
            for start in range(TABLE_ROWS, len(rows), TABLE_ROWS - len(header)):
                add(block, header + rows[start : start + TABLE_ROWS - len(header)], title)
            continue
        previous_text = block.text
        if owner and (owner.section, owner.heading) != (block.section, block.heading):
            add(owner, pending)
            pending = []
        owner = block
        for sentence in split_sentences(block.text):
            if pending and sum(len(s.split()) for s in pending) + len(sentence.split()) > PASSAGE_WORDS:
                add(owner, pending)
                pending = []
            pending.append(sentence)
    if owner:
        add(owner, pending)
    return passages


def tokens(text: str) -> list[str]:
    """Lower-case words without stop words, with common endings removed."""
    return [_stem(word) for word in _TOKEN.findall(text.lower()) if word not in _STOP]


def _stem(word: str) -> str:
    """Folds "employees", "employed" and "employ" together. Rough, but the same for questions and text."""
    for ending, replacement in _ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word[: -len(ending)] + replacement
    return word


class Bm25:
    def __init__(self, texts: Sequence[str], k1: float = 1.2, b: float = 0.75) -> None:
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for number, text in enumerate(texts):
            counts = Counter(tokens(text))
            lengths.append(sum(counts.values()))
            for word, count in counts.items():
                self._postings[word].append((number, count))
        self._count = len(texts)
        mean = sum(lengths) / max(1, len(lengths)) or 1.0
        self._norm = [k1 * (1 - b + b * length / mean) for length in lengths]
        self._k1 = k1

    def scores(self, query: str) -> np.ndarray:
        result = np.zeros(self._count, dtype=np.float32)
        for word in set(tokens(query)):
            postings = self._postings.get(word, [])
            idf = math.log(1 + (self._count - len(postings) + 0.5) / (len(postings) + 0.5))
            for number, count in postings:
                result[number] += idf * count * (self._k1 + 1) / (count + self._norm[number])
        return result


class SearchIndex:
    def __init__(self, passages: Sequence[Passage], vectors: np.ndarray, models: SearchModels) -> None:
        if len(passages) != len(vectors):
            raise ValueError("every passage needs one vector")
        self.passages = list(passages)
        self._vectors = vectors
        self._models = models
        self._bm25 = Bm25([p.searchable for p in passages])
        self._years = np.array([p.year for p in passages])

    def search(
        self, query: str, limit: int = 5, year: int | None = None, mode: Mode = "reranked"
    ) -> list[Passage]:
        # A date in the question would pull in every passage that mentions dates. Use it to pick the report.
        named = {int(y) for y in _YEAR_PHRASE.findall(query)} & {int(y) for y in self._years}
        if year is None and len(named) == 1:
            (year,) = named
            rest = _YEAR_PHRASE.sub("", query)
            query = rest if tokens(rest) else query
        allowed = np.ones(len(self.passages), bool) if year is None else self._years == year
        rankings = []
        if mode != "meaning":
            rankings.append(_ranking(self._bm25.scores(query), allowed, positive_only=True))
        if mode != "keyword":
            rankings.append(_ranking(self._vectors @ self._models.embed([query])[0], allowed))
        merged: dict[int, float] = defaultdict(float)
        for ranking in rankings:
            for rank, number in enumerate(ranking):
                merged[number] += 1 / (_RRF_K + rank + 1)
        best = sorted(merged, key=lambda number: -merged[number])
        if mode == "reranked":
            best = best[:CANDIDATES]
            scores = self._models.rerank(query, [self.passages[n].searchable for n in best])
            best = [best[position] for position in np.argsort(-scores, kind="stable")]
        return [self.passages[number] for number in best[:limit]]


def _ranking(scores: np.ndarray, allowed: np.ndarray, positive_only: bool = False) -> list[int]:
    scores = np.where(allowed, scores, -np.inf)
    order = np.argsort(-scores, kind="stable")[: CANDIDATES * 2]
    floor = 0.0 if positive_only else -np.inf
    return [int(n) for n in order if scores[n] > floor]

"""Finds what was added, dropped and reworded between two years of the same section.

No language model is involved, so a change shown here is always really in the filings. The steps:

1. Paragraphs that are word for word the same are paired off.
2. The rest are paired by the best overall assignment on a similarity score. Pairs that are close
   enough count as rewording.
3. What is left was added or dropped, unless most of it appears elsewhere in the other filing, in
   which case it only moved.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import pairwise
from typing import Literal

import numpy as np
from scipy.optimize import linear_sum_assignment

from .filing import Block

Embed = Callable[[Sequence[str]], np.ndarray]
Kind = Literal["added", "dropped", "reworded"]
Op = Literal["same", "added", "dropped"]

SAME_PARAGRAPH = 0.55
MOVED_SHARE = 0.6
MIN_WORDS = 8  # shorter blocks are headings and labels

_WORD = re.compile(r"[A-Za-z0-9$€£%][\w$%.,'’&/-]*")
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+(?=[A-Z•“\"])")
_ROUTINE = re.compile(
    r"^(\d{4}|\d{1,2}|january|february|march|april|may|june|july|august|september|october|november|"
    r"december|fiscal|year|years|first|second|third|fourth|quarter|ended|and|the|of|in|a|an|or|,)$",
    re.I,
)
_HEDGE = re.compile(r"\b(could|may|might|would|if)\b", re.I)
_HAPPENS = re.compile(r"\b(has|have|had|was|were|is|are)\b", re.I)
_DENIED = re.compile(r"\b(not|no|never)\b", re.I)
_PERCENT = re.compile(r"\d[\d.,]*%")
_HAPPENED = re.compile(
    r"\b(?:has|have|had|was|were)\s+(?:\w+ly\s+)?(?:been\s+)?(?:adversely\s+|negatively\s+)?"
    r"(?:experienced|been|incurred|received|imposed|announced|resulted|affected|impacted|reduced|"
    r"delayed|required|restricted|filed|subject|named|begun|led|increased|decreased|declined|lost)\b"
    r"|\bwe (?:experienced|incurred|recorded|received|lost|recognized)\b",
    re.I,
)


@dataclass(frozen=True)
class Piece:
    """A run of words in a side-by-side comparison."""

    op: Op
    text: str


@dataclass(frozen=True)
class Change:
    kind: Kind
    old: Block | None
    new: Block | None
    pieces: list[Piece]
    words_changed: int
    first_mentions: list[str] = field(default_factory=list)
    became_real: bool = False

    @property
    def weight(self) -> float:
        """How far up the list the change goes. Realised risks and new names count most."""
        size = min(self.words_changed, 150) / 150
        share = 0.5 if self._percentage_changed else 0.0
        return size + share + 0.5 * min(len(self.first_mentions), 3) + (1.0 if self.became_real else 0.0)

    @property
    def _percentage_changed(self) -> bool:
        before, after = (
            {x for p in self.pieces if p.op == op for x in _PERCENT.findall(p.text)}
            for op in ("dropped", "added")
        )
        return bool(before and after and before != after)


def compare(old: Sequence[Block], new: Sequence[Block], section: str, embed: Embed) -> list[Change]:
    """Compare one section. The full filings are needed to tell "added" from "moved here"."""
    before, after = _paragraphs(old, section), _paragraphs(new, section)
    before, after = _remove_identical(before, after)
    pairs = _pair_up(before, after, embed)

    changes: list[Change] = []
    old_words, new_words = _vocabulary(old), _vocabulary(new)
    seen: set[tuple[str, str]] = set()
    for i, j in pairs:
        # The summary at the top repeats the headings below, so the same edit can appear twice.
        edit = (_normal(before[i].text), _normal(after[j].text))
        if edit in seen:
            continue
        seen.add(edit)
        pieces = diff_words(before[i].text, after[j].text)
        changed = [w for p in pieces if p.op != "same" for w in _WORD.findall(p.text)]
        if all(_ROUTINE.match(word.strip(".,")) for word in changed):
            continue  # only dates rolled forward
        inserted = " ".join(p.text for p in pieces if p.op == "added")
        changes.append(
            Change(
                "reworded",
                before[i],
                after[j],
                pieces,
                len(changed),
                _first_mentions(after[j].text, inserted, old_words),
                _became_real(before[i].text, after[j].text) or _hedge_replaced(pieces),
            )
        )

    matched_old, matched_new = {i for i, _ in pairs}, {j for _, j in pairs}
    old_sentences, new_sentences = SentenceIndex(old), SentenceIndex(new)
    for j, block in enumerate(after):
        if j not in matched_new and old_sentences.share_found(block.text) < MOVED_SHARE:
            mentions = _first_mentions(block.text, block.text, old_words)
            size = len(_WORD.findall(block.text))
            changes.append(Change("added", None, block, [Piece("added", block.text)], size, mentions))
    for i, block in enumerate(before):
        if i not in matched_old and new_sentences.share_found(block.text) < MOVED_SHARE:
            mentions = _first_mentions(block.text, block.text, new_words)
            size = len(_WORD.findall(block.text))
            changes.append(Change("dropped", block, None, [Piece("dropped", block.text)], size, mentions))
    return sorted(changes, key=lambda change: -change.weight)


def _paragraphs(blocks: Sequence[Block], section: str) -> list[Block]:
    return [
        b for b in blocks if b.section == section and b.kind == "text" and len(b.text.split()) >= MIN_WORDS
    ]


def _normal(text: str) -> str:
    return " ".join(word.lower().rstrip(".,") for word in _WORD.findall(text))


def _remove_identical(old: list[Block], new: list[Block]) -> tuple[list[Block], list[Block]]:
    shared = Counter(_normal(b.text) for b in old) & Counter(_normal(b.text) for b in new)

    def rest(blocks: list[Block]) -> list[Block]:
        left = shared.copy()
        kept = []
        for block in blocks:
            key = _normal(block.text)
            if left[key] > 0:
                left[key] -= 1
            else:
                kept.append(block)
        return kept

    return rest(old), rest(new)


def _pair_up(old: list[Block], new: list[Block], embed: Embed) -> list[tuple[int, int]]:
    if not old or not new:
        return []
    meaning = embed([b.text for b in old]) @ embed([b.text for b in new]).T
    wording = _word_overlap([b.text for b in old], [b.text for b in new])
    score = (meaning + wording) / 2
    rows, columns = linear_sum_assignment(-score)
    return [(int(i), int(j)) for i, j in zip(rows, columns, strict=True) if score[i, j] >= SAME_PARAGRAPH]


def _word_overlap(old: list[str], new: list[str]) -> np.ndarray:
    """Share of the shorter text's word pairs found in the longer one, so added sentences don't hurt."""

    def pairs(text: str) -> set[tuple[str, str]]:
        words = _normal(text).split()
        return set(pairwise(words))

    old_pairs, new_pairs = [pairs(t) for t in old], [pairs(t) for t in new]
    overlap = np.zeros((len(old), len(new)), dtype=np.float32)
    for i, a in enumerate(old_pairs):
        for j, b in enumerate(new_pairs):
            if a and b:
                overlap[i, j] = len(a & b) / min(len(a), len(b))
    return overlap


def diff_words(old: str, new: str) -> list[Piece]:
    a, b = old.split(), new.split()
    pieces: list[Piece] = []

    def add(op: Op, words: list[str]) -> None:
        if not words:
            return
        if pieces and pieces[-1].op == op:
            pieces[-1] = Piece(op, pieces[-1].text + " " + " ".join(words))
        else:
            pieces.append(Piece(op, " ".join(words)))

    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal" and j2 - j1 < 2 and pieces and (i1 > 0 and i2 < len(a)):
            # A single shared word between two edits makes a comparison harder to read, not easier.
            add("dropped", a[i1:i2])
            add("added", b[j1:j2])
        elif tag == "equal":
            add("same", b[j1:j2])
        else:
            add("dropped", a[i1:i2])
            add("added", b[j1:j2])
    return _group(pieces)


def _group(pieces: list[Piece]) -> list[Piece]:
    """Between two unchanged runs, put everything dropped before everything added."""
    grouped: list[Piece] = []
    dropped: list[str] = []
    added: list[str] = []

    def flush() -> None:
        if dropped:
            grouped.append(Piece("dropped", " ".join(dropped)))
        if added:
            grouped.append(Piece("added", " ".join(added)))
        dropped.clear()
        added.clear()

    for piece in pieces:
        if piece.op == "same":
            flush()
            grouped.append(piece)
        else:
            (dropped if piece.op == "dropped" else added).append(piece.text)
    flush()
    return grouped


class SentenceIndex:
    """Answers "how much of this paragraph is already in that filing?"."""

    def __init__(self, blocks: Sequence[Block]) -> None:
        self._by_trigram: dict[tuple[str, ...], set[int]] = defaultdict(set)
        self._sizes: list[int] = []
        for block in blocks:
            for sentence in split_sentences(block.text):
                trigrams = _trigrams(sentence)
                for trigram in trigrams:
                    self._by_trigram[trigram].add(len(self._sizes))
                self._sizes.append(len(trigrams))

    def share_found(self, text: str) -> float:
        """Share of the words that sit in sentences with a near copy in the indexed filing."""
        total = found = 0
        for sentence in split_sentences(text):
            trigrams = _trigrams(sentence)
            if not trigrams:
                continue
            total += len(trigrams)
            hits = Counter(s for t in trigrams for s in self._by_trigram.get(t, ()))
            if hits and max(hits.values()) / len(trigrams) >= 0.6:
                found += len(trigrams)
        return found / total if total else 0.0


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_END.split(text) if s]


def _trigrams(sentence: str) -> set[tuple[str, ...]]:
    words = _normal(sentence).split()
    return set(zip(words, words[1:], words[2:], strict=False))


def _vocabulary(blocks: Sequence[Block]) -> set[str]:
    return {word for b in blocks for word in _normal(b.text).split()}


def _first_mentions(text: str, changed: str, other_words: set[str]) -> list[str]:
    """Names in the changed words that the other filing never uses anywhere."""
    changed_words = set(_WORD.findall(changed))
    names: dict[str, None] = {}
    for sentence in split_sentences(text):
        for word in _WORD.findall(sentence)[1:]:  # the first word is capitalised anyway
            bare = re.sub(r"[’']s$", "", word.rstrip(".,"))
            if re.search(r"-[a-z]", bare):
                continue  # "China-specific" is a description, not a name
            if word in changed_words and bare[:1].isupper() and len(bare) > 2 and not _ROUTINE.match(bare):
                known = {bare.lower(), bare.lower() + "s", bare.lower().rstrip("s"), bare.lower() + "'s"}
                if not known & other_words:
                    names[bare] = None
    return list(names)


def _became_real(old: str, new: str) -> bool:
    """True when a sentence about what could happen now says that it did.

    This compares matching sentences, not whole paragraphs, so "may" in one place and "have been" in
    another don't count.
    """
    old_sentences = split_sentences(old)
    for sentence in split_sentences(new):
        if not _HAPPENED.search(sentence):
            continue
        words = set(_normal(sentence).split())
        for earlier in old_sentences:
            earlier_words = set(_normal(earlier).split())
            overlap = len(words & earlier_words) / max(1, min(len(words), len(earlier_words)))
            if overlap >= 0.6 and _HEDGE.search(earlier) and not _HAPPENED.search(earlier):
                return True
    return False


def _hedge_replaced(pieces: Sequence[Piece]) -> bool:
    """True when an edit swaps "may" or "could" for words that say it happens, as in "has" or "is".

    Only short edits count: in a rewritten passage the two words need not be about the same thing.
    """
    return any(
        before.op == "dropped"
        and after.op == "added"
        and len(before.text.split()) <= 12
        and len(after.text.split()) <= 30
        and _HEDGE.search(before.text) is not None
        and _HAPPENS.search(after.text) is not None
        and not _HAPPENS.search(before.text)
        and not _DENIED.search(after.text)
        for before, after in pairwise(pieces)
    )

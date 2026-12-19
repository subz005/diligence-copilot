"""How reliably are changes found? Plants known edits in real risk factors and scores the comparison.

    python eval/changes.py

For each company, the latest risk factors section is copied and edited at random: paragraphs are
dropped, paragraphs from its Business section are inserted, some are reworded, and some only move. Every
edit is known, so precision and recall can be counted. Planted edits are tidier than what a company's
lawyers do, so read the scores as an upper bound.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

from diligence_copilot.compare import compare, split_sentences
from diligence_copilot.filing import Block, parse_filing
from diligence_copilot.library import read_companies
from diligence_copilot.models import Models

ROOT = Path(__file__).parent.parent
EDITS = 10  # of each kind, per company
ROUNDS = 2
SYNONYMS = {
    "could": "may",
    "may": "could",
    "adversely": "negatively",
    "significant": "substantial",
    "harm": "hurt",
    "customers": "clients",
    "increase": "rise",
    "products": "goods",
    "including": "such as",
    "result": "outcome",
}


def reword(text: str, chance: random.Random) -> str:
    """Delete about a third of the sentences, shuffle the rest, and swap common words for others."""
    sentences = split_sentences(text)
    kept = chance.sample(sentences, max(1, round(len(sentences) * 2 / 3)))
    return re.sub(r"\w+", lambda m: SYNONYMS.get(m.group(), m.group()), " ".join(kept))


def plant(
    original: list[Block], donor: list[Block], chance: random.Random
) -> tuple[list[Block], dict[str, set[str]]]:
    texts = [b.text for b in original]
    unique = [t for t in dict.fromkeys(texts) if 40 <= len(t.split()) <= 400 and texts.count(t) == 1]
    picked = chance.sample([t for t in unique if reword(t, random.Random(0)) != t], EDITS * 3)
    dropped, reworded, moved = picked[:EDITS], picked[EDITS : 2 * EDITS], picked[2 * EDITS :]
    inserted = chance.sample([b.text for b in donor if 40 <= len(b.text.split()) <= 400], EDITS)

    rewritten = {t: reword(t, chance) for t in reworded}
    result = [rewritten.get(t, t) for t in texts if t not in dropped and t not in moved]
    for text in [*inserted, *moved]:
        result.insert(chance.randrange(len(result)), text)
    blocks = [replace(original[0], index=n, text=t) for n, t in enumerate(result)]
    truth = {"dropped": set(dropped), "added": set(inserted), "reworded": set(reworded)}
    return blocks, truth


def main() -> None:
    models = Models()
    companies = read_companies(ROOT / "data" / "companies.yaml")
    sections, donors = {}, {}
    for company in companies:
        path = ROOT / "data" / "filings" / f"{company.ticker}-{company.filings[0].year}.htm"
        if path.exists():
            prose = [b for b in parse_filing(path.read_bytes()) if b.kind == "text"]
            sections[company.ticker] = [b for b in prose if b.section == "1A"]
            donors[company.ticker] = [b for b in prose if b.section == "1"]

    counts: Counter[str] = Counter()
    for ticker in sections:
        for round_number in range(ROUNDS):
            chance = random.Random(f"{ticker}-{round_number}")
            edited, truth = plant(sections[ticker], donors[ticker], chance)
            found: dict[str, set[str]] = {"dropped": set(), "added": set(), "reworded": set()}
            for change in compare(sections[ticker], edited, "1A", models.embed):
                block = change.new if change.kind == "added" else change.old
                assert block is not None
                found[change.kind].add(block.text)
            for kind in truth:
                counts[f"{kind} correct"] += len(truth[kind] & found[kind])
                counts[f"{kind} missed"] += len(truth[kind] - found[kind])
                counts[f"{kind} wrong"] += len(found[kind] - truth[kind])

    results: dict[str, object] = {"companies": list(sections), "rounds": ROUNDS}
    for kind in ("added", "dropped", "reworded"):
        correct, missed, wrong = (counts[f"{kind} {word}"] for word in ("correct", "missed", "wrong"))
        results[kind] = {
            "planted": correct + missed,
            "precision": round(correct / max(1, correct + wrong), 3),
            "recall": round(correct / max(1, correct + missed), 3),
        }
        print(kind, results[kind])
    (ROOT / "eval" / "results-changes.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

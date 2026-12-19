"""Does search find the right passage? Compares keywords, meaning, both, and both plus reranking.

    python eval/search.py

Each question in eval/questions.yaml names text that only the right passages contain. "top 5" is the share
of questions with such a passage in the first five results, which is what the language model gets to see.
"mean rank score" is 1 for first place, 1/2 for second, and so on, averaged (MRR over the first ten).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import get_args

import yaml

from diligence_copilot.library import load_all
from diligence_copilot.models import Models
from diligence_copilot.search import Mode

ROOT = Path(__file__).parent.parent


def main() -> None:
    questions = yaml.safe_load((ROOT / "eval" / "questions.yaml").read_text(encoding="utf-8"))
    companies = load_all(ROOT / "data" / "index", Models())
    cases = [
        (companies[ticker].index, case)
        for ticker, group in questions.items()
        if ticker in companies
        for case in group["answerable"]
    ]
    results: dict[str, object] = {"questions": len(cases)}
    for mode in get_args(Mode):
        ranks = []
        for index, case in cases:
            gold = re.compile(case["gold"])
            found = index.search(case["question"], limit=10, mode=mode)
            rank = next((n for n, p in enumerate(found, 1) if gold.search(" ".join(p.lines))), 0)
            ranks.append(rank)
            if mode == "reranked" and not 1 <= rank <= 5:
                print("  missed:", case["question"], f"(rank {rank})" if rank else "(not in the top 10)")
        results[mode] = {
            "top 5": round(sum(1 <= r <= 5 for r in ranks) / len(ranks), 3),
            "mean rank score": round(sum(1 / r for r in ranks if r) / len(ranks), 3),
        }
        print(mode, results[mode], ranks)
    (ROOT / "eval" / "results-search.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

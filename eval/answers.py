"""Are the answers right, and does it stay quiet when the filings have no answer?

    python eval/answers.py

Uses the language model set in .env and takes about half a minute per question on a laptop. An answer
counts as right when it contains one of the expected figures or names. That is a rough check, so every
answer is saved to eval/results-answers.json to be read by a person.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv

from diligence_copilot.answer import ChatModel, LanguageModelError, answer_question
from diligence_copilot.app import PASSAGES_PER_QUESTION
from diligence_copilot.library import load_all
from diligence_copilot.models import Models

ROOT = Path(__file__).parent.parent


def main() -> None:
    load_dotenv(ROOT / ".env")
    models = Models()
    model = ChatModel(os.environ["LLM_BASE_URL"], os.environ.get("LLM_API_KEY", ""), os.environ["LLM_MODEL"])
    companies = load_all(ROOT / "data" / "index", models)
    questions = yaml.safe_load((ROOT / "eval" / "questions.yaml").read_text(encoding="utf-8"))
    cases = []
    for ticker, group in questions.items():
        if ticker in companies:
            cases += [(ticker, case["question"], case["expect"]) for case in group["answerable"]]
            cases += [(ticker, question, None) for question in group["unanswerable"]]

    records = []
    for ticker, question, expect in cases:
        start = time.perf_counter()
        passages = companies[ticker].index.search(question, limit=PASSAGES_PER_QUESTION)
        try:
            answer = answer_question(question, passages, model, models)
        except LanguageModelError as error:
            outcome, shown, removed = "error", [str(error)], 0
        else:
            shown, removed = [s.text for s in answer.statements], answer.removed
            text = " ".join(shown).lower()
            if expect is None:
                outcome = "answered but should not" if shown else "rightly silent"
            elif not shown:
                outcome = "silent but should answer"
            else:
                outcome = "right" if any(e.lower() in text for e in expect) else "wrong or off topic"
        seconds = round(time.perf_counter() - start)
        records.append(
            {
                "company": ticker,
                "question": question,
                "outcome": outcome,
                "shown": shown,
                "removed": removed,
                "seconds": seconds,
            }
        )
        print(
            f"[{outcome}, {seconds}s, {removed} removed] {question}\n    " + "\n    ".join(shown), flush=True
        )

    totals: dict[str, int] = {}
    for record in records:
        totals[str(record["outcome"])] = totals.get(str(record["outcome"]), 0) + 1
    print(totals)
    result = {"model": os.environ["LLM_MODEL"], "totals": totals, "answers": records}
    (ROOT / "eval" / "results-answers.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from conftest import FakeLanguageModel, FakeModels
from diligence_copilot.answer import (
    ChatModel,
    Citation,
    LanguageModelError,
    answer_question,
    supporting_citations,
)
from diligence_copilot.filing import Block
from diligence_copilot.search import PASSAGE_WORDS, Bm25, Mode, Passage, SearchIndex, make_passages, tokens

# Passages


def test_passages_stay_short_and_lose_nothing() -> None:
    sentences = [f"Sentence number {n} has a few words in it." for n in range(100)]
    passages = make_passages([Block(0, "1A", "H", "text", " ".join(sentences))], 2025)
    assert [line for p in passages for line in p.lines] == sentences
    assert all(len(p.text.split()) <= PASSAGE_WORDS for p in passages)


def test_passages_do_not_cross_headings() -> None:
    blocks = [Block(0, "1A", "One", "text", "First."), Block(1, "1A", "Two", "text", "Second.")]
    assert [(p.heading, p.text) for p in make_passages(blocks, 2025)] == [
        ("One", "First."),
        ("Two", "Second."),
    ]


def test_long_tables_repeat_their_header() -> None:
    rows = ["2025 | 2024", "(in millions)"] + [f"Row {n} | {n} | {n}" for n in range(40)]
    blocks = [Block(0, "8", "", "text", "Sales by product:"), Block(1, "8", "", "table", "\n".join(rows))]
    tables = [p for p in make_passages(blocks, 2025) if p.is_table]
    assert len(tables) > 1
    assert all(p.lines[:2] == ("2025 | 2024", "(in millions)") for p in tables)
    assert {line for p in tables for line in p.lines} == set(rows)
    assert "Sales by product:" in tables[0].heading


# Search


def index(*texts: str, years: tuple[int, ...] | None = None) -> SearchIndex:
    models = FakeModels()
    years = years or (2025,) * len(texts)
    passages = [Passage(n, years[n], "1A", "", False, (text,)) for n, text in enumerate(texts)]
    return SearchIndex(passages, models.embed(list(texts)), models)


def test_rare_words_count_for_more() -> None:
    scores = Bm25(["tariffs on chips", "our chips", "our products", "our chips sell"]).scores("chips tariffs")
    assert scores.argmax() == 0
    assert scores[2] == 0


@pytest.mark.parametrize("mode", ["keyword", "meaning", "hybrid", "reranked"])
def test_every_mode_finds_the_obvious_passage(mode: Mode) -> None:
    found = index("Tariffs raise costs.", "Staff may leave.", "Courts may rule.").search(
        "tariffs", 1, mode=mode
    )
    assert found[0].text == "Tariffs raise costs."


def test_search_can_be_limited_to_one_year() -> None:
    found = index("Tariffs old.", "Tariffs new.", years=(2024, 2025)).search("tariffs", 5, year=2025)
    assert [p.year for p in found] == [2025]


def test_word_endings_do_not_matter() -> None:
    assert tokens("employ") == tokens("employed") == tokens("employee") == tokens("employees")
    assert tokens("delivery") == tokens("deliveries")
    assert tokens("increase") == tokens("increased") == tokens("increases") == tokens("increasing")
    assert tokens("need") != tokens("new")


def test_a_year_in_the_question_picks_the_report() -> None:
    texts = ["We employed 100 people.", "We employed 90 people.", "Results for 2025 and 2024 are below."]
    found = index(*texts, years=(2025, 2024, 2025)).search("How many did it employ at the end of 2024?")
    assert [p.year for p in found] == [2024]


def test_a_year_neither_report_covers_is_kept_as_a_search_word() -> None:
    found = index("Founded in 1993.", "We may lose customers.").search(
        "What happened in 1993?", mode="keyword"
    )
    assert found[0].text == "Founded in 1993."


def test_a_question_that_is_only_a_year_still_searches() -> None:
    found = index("Results for 2025.", "We may lose customers.", years=(2025, 2025))
    assert found.search("2025", mode="keyword")[0].text == "Results for 2025."


@pytest.mark.parametrize("reply", [{"choices": []}, {"choices": None}, "<html>", {"error": "x"}])
def test_an_unusable_reply_is_a_language_model_error(reply: object) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["content-length"]))
            body = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_: object) -> None: ...

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        model = ChatModel(f"http://127.0.0.1:{server.server_port}/v1", "", "m")
        with pytest.raises(LanguageModelError):
            model.ask("rules", "prompt", None, 10)
        server.shutdown()


def test_question_with_no_matching_words_does_not_crash() -> None:
    assert index("Tariffs raise costs.").search("zzz", mode="keyword") == []


# Answers

TEXT = Passage(0, 2025, "1A", "Trade", False, ("Tariffs cost us $5 million.", "We may raise prices."))
TABLE = Passage(1, 2025, "8", "Sales (in millions)", True, ("2025 | 2024", "Net sales | $1,200 | $1,000"))


def reply(answered: bool = True, **statements: list[int]) -> str:
    items = [{"text": text, "lines": lines} for text, lines in statements.items()]
    return json.dumps({"answered": answered, "statements": items})


def test_answers_quote_the_lines_the_model_pointed_at(models: FakeModels) -> None:
    model = FakeLanguageModel(reply(**{"Tariffs cost $5 million.": [1], "Sales were $1,200 million.": [4]}))
    answer = answer_question("What happened?", [TEXT, TABLE], model, models)
    assert [s.citations[0].quote for s in answer.statements] == [TEXT.lines[0], TABLE.lines[1]]
    assert answer.removed == 0
    assert "[4] Net sales" in model.prompts[0]


@pytest.mark.parametrize(
    ("text", "lines"),
    [
        ("Tariffs cost $6 million.", [1]),  # wrong figure
        ("Tariffs cost $5 billion.", [1]),  # right digits, wrong scale
        ("Tariffs cost $5 million.", [2]),  # figure is in another line
        ("Tariffs cost $5 million.", [99]),  # no such line
        ("Sales grew strongly.", [4]),  # a table row alone cannot back a claim without figures
    ],
)
def test_statements_the_lines_do_not_back_are_removed(
    models: FakeModels, text: str, lines: list[int]
) -> None:
    answer = answer_question("?", [TEXT, TABLE], FakeLanguageModel(reply(**{text: lines})), models)
    assert answer.statements == []
    assert answer.removed == 1


def test_statements_that_fail_the_entailment_check_are_removed(models: FakeModels) -> None:
    models.supported = False
    assert not supporting_citations("Tariffs helped us.", [Citation(TEXT, 0)], models)


def test_years_around_a_quote_may_be_mentioned(models: FakeModels) -> None:
    assert supporting_citations("In 2025 tariffs cost $5 million.", [Citation(TEXT, 0)], models)
    assert not supporting_citations("In 2019 tariffs cost $5 million.", [Citation(TEXT, 0)], models)


class PickyModels(FakeModels):
    """Supports a claim only when a quote contains every one of these words."""

    def __init__(self, *words: str) -> None:
        self.words = words

    def entailment(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        return np.array([0.9 if all(w in quote for w in self.words) else 0.1 for quote, _ in pairs])


def test_lines_that_do_not_back_the_statement_are_not_cited() -> None:
    both = [Citation(TEXT, 0), Citation(TEXT, 1)]
    assert supporting_citations("Tariffs were costly.", both, PickyModels("Tariffs")) == both[:1]


def test_lines_that_only_work_together_are_all_cited() -> None:
    both = [Citation(TEXT, 0), Citation(TEXT, 1)]
    assert supporting_citations("Tariffs may raise prices.", both, PickyModels("Tariffs", "raise")) == both


def test_a_line_holding_a_figure_is_kept() -> None:
    both = [Citation(TEXT, 0), Citation(TEXT, 1)]
    assert supporting_citations("Prices rise after $5 million.", both, PickyModels("raise")) == both


ASSETS = Passage(
    3,
    2026,
    "15",
    "Long-lived assets by country.",
    True,
    ("Jan 25, 2026 | Jan 26, 2025", "Long-lived assets: | (In millions)", "Israel | 1,471 | 840"),
)
INCOME = Passage(
    4,
    2026,
    "7",
    "Fiscal Year 2026 Summary",
    True,
    (
        "Jan 25, 2026 | Jan 26, 2025 | Change",
        "($ in millions, except per share data)",
        "Net income | $120,067 | $72,880 | Up 65%",
        "Other income | 12",
    ),
)


@pytest.mark.parametrize(
    ("text", "citation", "expected"),
    [
        ("The number of staff in Israel is 840 million.", Citation(ASSETS, 2), False),
        ("Long-lived assets in Israel were $840 million in 2025.", Citation(ASSETS, 2), True),
        ("Long-lived assets in Israel were $840 million in 2026.", Citation(ASSETS, 2), False),
        ("The net income for fiscal year 2026 was $120,067 million.", Citation(INCOME, 2), True),
        ("Net income was $120.067 billion in fiscal 2026.", Citation(INCOME, 2), True),
        ("Net income for fiscal year 2026 was $72,880 million.", Citation(INCOME, 2), False),
        ("Net income rose 65% in fiscal 2026.", Citation(INCOME, 2), True),
        ("Net income rose due to other income of $120,067 million.", Citation(INCOME, 2), False),
        (
            "Net income rose from $72,880 million in 2025 to $120,067 million in 2026.",
            Citation(INCOME, 2),
            True,
        ),
        ("Other income was $12 million in 2025.", Citation(INCOME, 3), False),  # which year is unclear
    ],
)
def test_a_table_figure_needs_the_right_row_and_year(
    models: FakeModels, text: str, citation: Citation, expected: bool
) -> None:
    assert bool(supporting_citations(text, [citation], models)) is expected


def test_a_repeated_statement_is_shown_once_with_all_its_sources(models: FakeModels) -> None:
    other = Passage(2, 2026, "1A", "Trade", False, ("Tariffs cost us $5 million.",))
    same = [{"text": "Tariffs cost money.", "lines": [1]}, {"text": "tariffs cost money", "lines": [3]}]
    model = FakeLanguageModel(json.dumps({"answered": True, "statements": same}))
    answer = answer_question("Costs?", [TEXT, other], model, models)
    assert [(s.text, [c.passage.year for c in s.citations]) for s in answer.statements] == [
        ("Tariffs cost money.", [2025, 2026])
    ]
    assert answer.removed == 0


def test_no_answer(models: FakeModels) -> None:
    assert answer_question("?", [TEXT], FakeLanguageModel(reply(answered=False)), models).statements == []
    assert answer_question("?", [], FakeLanguageModel("unused"), models).statements == []


def test_a_cut_off_reply_is_an_error_not_an_answer(models: FakeModels) -> None:
    with pytest.raises(LanguageModelError):
        answer_question("?", [TEXT], FakeLanguageModel('{"answered": true, "stat'), models)

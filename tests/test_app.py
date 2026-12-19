"""From HTML files on disk to API responses."""

from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx import Response
from pydantic import ValidationError

from conftest import FakeLanguageModel, FakeModels
from diligence_copilot.answer import LanguageModelError
from diligence_copilot.app import QUESTIONS_AT_ONCE, create_app
from diligence_copilot.library import CompanyInfo, load_all, prepare, read_companies
from diligence_copilot.visitors import TooManyQuestions, Visitors

TOPICS = [
    *("suppliers", "customers", "lawsuits", "earthquakes", "hackers"),
    *("taxes", "currencies", "patents", "recalls", "staff"),
]
SAME = [
    f"Problems with our {t} {n} could harm the results of the {t} unit." for n in range(3) for t in TOPICS
]
INFO = CompanyInfo.model_validate(
    {
        "ticker": "ACME",
        "name": "Acme",
        "filings": [
            {"year": 2025, "period_end": "2025-12-31", "url": "https://www.sec.gov/new.htm"},
            {"year": 2024, "period_end": "2024-12-31", "url": "https://www.sec.gov/old.htm"},
        ],
    }
)

NO_ANSWER = '{"answered": false, "statements": []}'


def write_filing(path: Path, paragraphs: list[str]) -> None:
    body = "".join(f"<p>{p}</p>" for p in paragraphs)
    path.write_text(f"<body><p>Item 1A. Risk Factors</p>{body}</body>", encoding="utf-8")


@pytest.fixture
def filings(tmp_path: Path) -> Path:
    write_filing(
        tmp_path / "ACME-2025.htm", [*SAME, "Tariffs on goods from Vietnam now raise our costs by 10%."]
    )
    write_filing(
        tmp_path / "ACME-2024.htm", [*SAME, "A new competitor may open shops close to each of our own."]
    )
    return tmp_path


@pytest.fixture
def client(filings: Path, models: FakeModels, language_model: FakeLanguageModel) -> TestClient:
    prepare(INFO, filings, filings / "index", models)
    return TestClient(create_app(load_all(filings / "index", models), models, language_model))


def test_companies(client: TestClient) -> None:
    (company,) = client.get("/api/companies").json()
    assert (company["added"], company["dropped"], company["reworded"], company["unchanged"]) == (1, 1, 0, 30)


def test_changes(client: TestClient) -> None:
    changes = client.get("/api/companies/ACME").json()["changes"]
    assert changes[0]["kind"] == "added"
    assert changes[0]["first_mentions"] == ["Vietnam"]
    assert client.get("/api/companies/NOPE").status_code == 404


def test_asking(client: TestClient, language_model: FakeLanguageModel) -> None:
    question = {"question": "tariffs Vietnam costs"}
    language_model.reply = json.dumps({"answered": False, "statements": []})
    assert client.post("/api/companies/ACME/ask", json=question).json()["statements"] == []

    found = re.search(r"\[(\d+)\] Tariffs on goods", language_model.prompts[0])
    assert found
    statement = {"text": "Tariffs raise costs by 10%.", "lines": [int(found.group(1))]}
    language_model.reply = json.dumps({"answered": True, "statements": [statement]})
    body = client.post("/api/companies/ACME/ask", json=question).json()
    citation = body["statements"][0]["citations"][0]
    assert "Vietnam" in citation["lines"][citation["line"]]
    assert (citation["year"], citation["url"]) == (2025, "https://www.sec.gov/new.htm")


def test_when_the_language_model_is_down_the_comparison_still_works(
    client: TestClient, language_model: FakeLanguageModel
) -> None:
    language_model.error = LanguageModelError("down")
    assert client.post("/api/companies/ACME/ask", json={"question": "tariffs?"}).status_code == 503
    assert client.get("/api/companies/ACME").status_code == 200


@pytest.mark.parametrize("question", ['""', '"     "', f'"{"x" * 401}"', "null", r'"\ud800abc"'])
def test_questions_are_checked(client: TestClient, question: str) -> None:
    headers = {"content-type": "application/json"}
    body = f'{{"question": {question}}}'
    response = client.post("/api/companies/ACME/ask", content=body, headers=headers)
    assert response.status_code == 422
    assert response.json() == {"detail": "Ask a question of 3 to 400 characters."}


def ask_from(client: TestClient, address: str) -> Response:
    visitor = TestClient(client.app, client=(address, 1))
    return visitor.post("/api/companies/ACME/ask", json={"question": "tariffs?"})


@pytest.mark.parametrize(
    ("visitors", "refusal"),
    [([str(n) for n in range(QUESTIONS_AT_ONCE + 1)], 503), (["same", "same"], 429)],
)
def test_questions_at_the_same_time_are_limited(
    client: TestClient,
    language_model: FakeLanguageModel,
    monkeypatch: pytest.MonkeyPatch,
    visitors: list[str],
    refusal: int,
) -> None:
    release = threading.Event()

    def wait(*_: object, **__: object) -> str:
        release.wait(10)
        return NO_ANSWER

    monkeypatch.setattr(language_model, "ask", wait)

    def ask(address: str) -> int:
        status = ask_from(client, address).status_code
        if status == refusal:
            release.set()
        return status

    with ThreadPoolExecutor(len(visitors)) as pool:
        statuses = sorted(pool.map(ask, visitors))
    assert statuses == [200] * (len(visitors) - 1) + [refusal]
    assert ask(visitors[0]) == 200


def test_one_visitor_cannot_ask_without_end(client: TestClient, language_model: FakeLanguageModel) -> None:
    language_model.reply = NO_ANSWER
    assert {ask_from(client, "eager").status_code for _ in range(20)} == {200}
    refused = ask_from(client, "eager")
    assert refused.status_code == 429
    assert refused.json()["detail"].endswith("Try again in 10 min.")
    assert int(refused.headers["retry-after"]) <= 600
    assert ask_from(client, "someone else").status_code == 200


def test_the_limit_wears_off() -> None:
    now = [0.0]
    visitors = Visitors(limit=1, seconds=60, clock=lambda: now[0])
    with visitors.asking("a"):
        pass
    now[0] = 59
    with pytest.raises(TooManyQuestions), visitors.asking("a"):
        pass
    now[0] = 61
    with visitors.asking("a"):
        pass


def test_pages_are_served_with_a_content_policy(client: TestClient) -> None:
    page = client.get("/")
    assert client.get("/healthz").status_code == 200
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
    assert page.headers["cache-control"] == "no-cache"
    assert "default-src 'none'" in page.headers["content-security-policy"]
    for name in ("app.js", "style.css", "icon.svg"):
        assert client.get(f"/static/{name}").status_code == 200


def test_a_filing_that_did_not_parse_is_refused(filings: Path, models: FakeModels) -> None:
    write_filing(filings / "ACME-2025.htm", ["Only one paragraph was found in this one."])
    with pytest.raises(ValueError, match="only 1 risk factor"):
        prepare(INFO, filings, filings / "index", models)


def test_companies_file_is_valid() -> None:
    companies = read_companies(Path(__file__).parent.parent / "data" / "companies.yaml")
    assert len(companies) == 6
    assert all(c.filings[0].period_end > c.filings[1].period_end for c in companies)


def test_addresses_must_be_on_sec_gov() -> None:
    data = INFO.model_dump(mode="json")
    data["filings"][0]["url"] = "https://example.com/new.htm"
    with pytest.raises(ValidationError):
        CompanyInfo.model_validate(data)

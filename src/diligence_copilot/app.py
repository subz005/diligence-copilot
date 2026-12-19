"""The website and its API."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Annotated, Any, Protocol

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .answer import (
    Citation,
    LanguageModel,
    LanguageModelError,
    SupportChecker,
    answer_question,
)
from .compare import Change
from .library import Company
from .search import SearchModels
from .visitors import TooManyQuestions, Visitors

PASSAGES_PER_QUESTION = 5
QUESTIONS_AT_ONCE = 4  # each holds a server thread for many seconds, and the pages need threads too
_STATIC = Path(__file__).parent / "static"
_HEADERS = {
    "content-security-policy": "default-src 'none'; style-src 'self'; script-src 'self'; connect-src 'self'; "
    "img-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
    "x-content-type-options": "nosniff",
    "cache-control": "no-cache",  # otherwise browsers keep running the old page after an upgrade
}
_BAD_QUESTION = "Ask a question of 3 to 400 characters."
_BUSY = "Other questions are being answered right now. Try again in a minute."
_MODEL_DOWN = "The language model isn't answering. The comparison still works without it."

log = logging.getLogger(__name__)


class LocalModels(SearchModels, SupportChecker, Protocol): ...


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(min_length=3, max_length=400)


def _find(request: Request, ticker: str) -> Company:
    company: Company | None = request.app.state.companies.get(ticker)
    if company is None:
        raise HTTPException(404, "There is no company with that ticker here.")
    return company


CompanyDep = Annotated[Company, Depends(_find)]


def _summary(company: Company) -> dict[str, Any]:
    kinds = [change.kind for change in company.changes]
    return {
        "ticker": company.info.ticker,
        "name": company.info.name,
        "new_year": company.info.filings[0].model_dump(mode="json"),
        "old_year": company.info.filings[1].model_dump(mode="json"),
        "added": kinds.count("added"),
        "dropped": kinds.count("dropped"),
        "reworded": kinds.count("reworded"),
        "became_real": sum(change.became_real for change in company.changes),
        "unchanged": company.unchanged,
    }


def _change(number: int, change: Change) -> dict[str, Any]:
    block = change.new or change.old
    return {
        "id": number,
        "kind": change.kind,
        "heading": block.heading if block else "",
        "pieces": [{"op": p.op, "text": p.text} for p in change.pieces],
        "words_changed": change.words_changed,
        "first_mentions": change.first_mentions,
        "became_real": change.became_real,
    }


def _citation(citation: Citation, company: Company) -> dict[str, Any]:
    passage = citation.passage
    url = next(f.url for f in company.info.filings if f.year == passage.year)
    return {
        "year": passage.year,
        "section": passage.section,
        "heading": passage.heading,
        "is_table": passage.is_table,
        "lines": passage.lines,
        "line": citation.line,
        "url": url,
    }


def create_app(companies: dict[str, Company], models: LocalModels, language_model: LanguageModel) -> FastAPI:
    app = FastAPI(title="Diligence copilot")
    app.state.companies = companies
    app.add_middleware(GZipMiddleware)
    slots = threading.BoundedSemaphore(QUESTIONS_AT_ONCE)
    visitors = Visitors()

    @app.middleware("http")
    async def security_headers(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        if not request.url.path.startswith("/docs"):
            response.headers.update(_HEADERS)
        return response

    @app.exception_handler(RequestValidationError)
    async def bad_question(_: Request, __: RequestValidationError) -> JSONResponse:
        return JSONResponse({"detail": _BAD_QUESTION}, status_code=422)

    @app.exception_handler(TooManyQuestions)
    async def too_many_questions(_: Request, error: TooManyQuestions) -> JSONResponse:
        headers = {"retry-after": str(error.retry_after)}
        return JSONResponse({"detail": str(error)}, status_code=429, headers=headers)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/companies")
    def list_companies() -> list[dict[str, Any]]:
        return [_summary(company) for company in companies.values()]

    @app.get("/api/companies/{ticker}")
    def show_company(company: CompanyDep) -> dict[str, Any]:
        return {
            **_summary(company),
            "changes": [_change(number, change) for number, change in enumerate(company.changes)],
        }

    # A plain function on purpose: it takes seconds, and FastAPI runs it in a thread.
    @app.post("/api/companies/{ticker}/ask")
    def ask(company: CompanyDep, body: Question, request: Request) -> dict[str, Any]:
        if not slots.acquire(blocking=False):
            raise HTTPException(503, _BUSY)
        try:
            with visitors.asking(request.client.host if request.client else ""):
                passages = company.index.search(body.question, limit=PASSAGES_PER_QUESTION)
                answer = answer_question(body.question, passages, language_model, models)
        except LanguageModelError as error:
            log.warning("language model failed: %s", error)
            raise HTTPException(503, _MODEL_DOWN) from error
        finally:
            slots.release()
        return {
            "statements": [
                {"text": s.text, "citations": [_citation(c, company) for c in s.citations]}
                for s in answer.statements
            ],
            "removed": answer.removed,
        }

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(_STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=_STATIC), name="static")
    return app

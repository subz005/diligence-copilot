"""Prepares filings for the website and loads them back.

Preparing a company takes about a minute on a laptop, so the result is saved to disk: its passages,
their vectors and the list of changes.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

from .compare import Change, Piece, compare
from .filing import Block, parse_filing
from .search import Passage, SearchIndex, SearchModels, make_passages

COMPARED_SECTION = "1A"
MIN_SECTION_PARAGRAPHS = 20


class FilingInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    year: int
    period_end: date
    url: str = Field(pattern=r"^https://www\.sec\.gov/")


class CompanyInfo(BaseModel):
    """``filings`` holds this year's report first, then last year's."""

    model_config = ConfigDict(extra="forbid")
    ticker: str = Field(pattern=r"^[A-Z.]{1,6}$")
    name: str
    filings: list[FilingInfo] = Field(min_length=2, max_length=2)


@dataclass(frozen=True)
class Company:
    info: CompanyInfo
    changes: list[Change]
    unchanged: int  # risk paragraphs that are word for word the same
    index: SearchIndex


def read_companies(path: Path) -> list[CompanyInfo]:
    return [CompanyInfo.model_validate(c) for c in yaml.safe_load(path.read_text(encoding="utf-8"))]


def prepare(info: CompanyInfo, filings: Path, output: Path, models: SearchModels) -> dict[str, int]:
    """Parse, compare and index one company. Returns counts to show as progress."""
    new_info, old_info = info.filings
    new, old = (
        parse_filing((filings / f"{info.ticker}-{f.year}.htm").read_bytes()) for f in (new_info, old_info)
    )
    for filing, blocks in ((new_info, new), (old_info, old)):
        found = sum(b.section == COMPARED_SECTION for b in blocks)
        if found < MIN_SECTION_PARAGRAPHS:
            raise ValueError(f"{info.ticker} {filing.year}: only {found} risk factor paragraphs were found")

    changes = compare(old, new, COMPARED_SECTION, models.embed)
    passages = make_passages(new, new_info.year)
    passages += make_passages(old, old_info.year, first_id=len(passages))
    vectors = models.embed([p.searchable for p in passages])
    unchanged = _count_unchanged(old, new)

    # Build beside the old version and swap, so a failure never leaves half an index behind.
    partial = output / f"{info.ticker}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    data = {
        "info": info.model_dump(mode="json"),
        "unchanged": unchanged,
        "changes": [asdict(c) for c in changes],
        "passages": [asdict(p) for p in passages],
    }
    (partial / "data.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    np.save(partial / "vectors.npy", vectors)
    shutil.rmtree(output / info.ticker, ignore_errors=True)
    partial.rename(output / info.ticker)
    return {"passages": len(passages), "changes": len(changes), "unchanged": unchanged}


def _count_unchanged(old: Sequence[Block], new: Sequence[Block]) -> int:
    before = {b.text for b in old if b.section == COMPARED_SECTION}
    return sum(b.text in before and len(b.text.split()) >= 8 for b in new if b.section == COMPARED_SECTION)


def load(folder: Path, models: SearchModels) -> Company:
    data: dict[str, Any] = json.loads((folder / "data.json").read_text(encoding="utf-8"))
    passages = [Passage(**{**p, "lines": tuple(p["lines"])}) for p in data["passages"]]
    return Company(
        CompanyInfo.model_validate(data["info"]),
        [_change(c) for c in data["changes"]],
        data["unchanged"],
        SearchIndex(passages, np.load(folder / "vectors.npy"), models),
    )


def _change(data: dict[str, Any]) -> Change:
    return Change(
        **{
            **data,
            "old": Block(**data["old"]) if data["old"] else None,
            "new": Block(**data["new"]) if data["new"] else None,
            "pieces": [Piece(**p) for p in data["pieces"]],
        }
    )


def load_all(folder: Path, models: SearchModels) -> dict[str, Company]:
    ready = [p for p in sorted(folder.glob("*")) if (p / "data.json").exists() and p.suffix != ".partial"]
    companies = [load(path, models) for path in ready]
    return {company.info.ticker: company for company in companies}

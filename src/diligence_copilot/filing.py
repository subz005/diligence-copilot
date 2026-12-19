"""Turns a 10-K's HTML into a list of paragraphs and tables, each labelled with its section.

Filings are written by many different tools, so nothing here depends on one company's markup. The only
things assumed are that text sits in block elements and that sections start with "Item 1A" and so on.
"""

from __future__ import annotations

import re
import warnings
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from bs4.element import NavigableString, PageElement, Tag

SECTIONS = {
    "1": "Business",
    "1A": "Risk factors",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal proceedings",
    "5": "Market for shares",
    "7": "Management's discussion",
    "7A": "Market risk",
    "8": "Financial statements",
    "9A": "Controls",
}

_BLOCK_TAGS = {"div", "p", "table", "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6", "section", "body"}
_ITEM = re.compile(r"^\s*(?:part\s+[iv]+[\s,.\-–—]*)?item\s*(\d{1,2}\s*[abc]?)\b[\s.:\-–—]*(.*)$", re.I)
_BULLET = re.compile(r"^[•●▪■◦·\-–—*]$")
_FURNITURE = re.compile(r"^(\d{1,3}|table of contents|part [iv]+(, [iv]+)*(,? item .*)?|index)$", re.I)
_BARE_ITEM = re.compile(r"^item \d{1,2}[abc]?(, \d{1,2}[abc]?)*$", re.I)
_ENDS_SENTENCE = re.compile(r"[.!?:;][\"”’')\]]*$")
_HIDDEN = re.compile(r"display\s*:\s*none", re.I)
_BOLD = re.compile(r"font-weight\s*:\s*(bold|[6-9]00)", re.I)
_ITALIC = re.compile(r"font-style\s*:\s*italic", re.I)


@dataclass(frozen=True)
class Block:
    """One paragraph or table. ``heading`` is the nearest emphasised line above it."""

    index: int
    section: str
    heading: str
    kind: Literal["text", "table"]
    text: str


@dataclass
class _Raw:
    text: str
    kind: Literal["text", "table"]
    emphasised: bool = False


def parse_filing(html: str | bytes) -> list[Block]:
    with warnings.catch_warnings():
        # Filings are XHTML, but the forgiving HTML parser also copes with the ones that are malformed.
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(["ix:header", "script", "style", "head"]):
        tag.decompose()
    for tag in soup.find_all(style=_HIDDEN):
        tag.decompose()
    raw: list[_Raw] = []
    _walk(soup.body or soup, raw)
    return _label(_join_split_paragraphs(_drop_furniture(raw)))


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u00a0", " ").replace("\u200b", "")).strip()


def _walk(node: Tag, out: list[_Raw]) -> None:
    """Collect text in reading order. Runs of inline content between blocks count as one paragraph."""
    if node.name == "table":
        _table(node, out)
        return
    inline: list[PageElement] = []

    def flush() -> None:
        text = _clean("".join(_text(item) for item in inline))
        if text:
            out.append(_Raw(text, "text", _is_emphasised(inline)))
        inline.clear()

    for child in node.children:
        if isinstance(child, Tag) and (child.name in _BLOCK_TAGS or child.find(list(_BLOCK_TAGS))):
            flush()
            _walk(child, out)
        elif isinstance(child, Tag) and child.name == "hr":
            flush()
        else:
            inline.append(child)
    flush()


def _text(item: PageElement) -> str:
    if isinstance(item, Tag):
        return "\n" if item.name == "br" else "".join(_text(child) for child in item.children)
    return str(item) if type(item) is NavigableString else ""  # skips comments


def _is_emphasised(items: list[PageElement]) -> bool:
    """True when every visible piece of text is bold or italic."""
    strings: list[NavigableString] = []
    for item in items:
        if isinstance(item, Tag):
            strings.extend(s for s in item.find_all(string=True) if _clean(str(s)))
        elif isinstance(item, NavigableString) and _clean(str(item)):
            strings.append(item)
    return bool(strings) and all(_has_emphasis(s) for s in strings)


def _has_emphasis(string: NavigableString) -> bool:
    for parent in string.parents:
        style = str(parent.get("style", ""))
        if parent.name in ("b", "strong", "i", "em") or _BOLD.search(style) or _ITALIC.search(style):
            return True
        if parent.name in _BLOCK_TAGS:
            return False
    return False


def _table(table: Tag, out: list[_Raw]) -> None:
    rows: list[list[str]] = []
    for row in table.find_all("tr"):
        cells = [_clean(_text(cell)) for cell in row.find_all(["td", "th"])]
        cells = _join_symbols([cell for cell in cells if cell])
        if cells:
            rows.append(cells)
    # Bullets and headings are often laid out as tables. Those are prose, not data.
    if all(len(row) == 1 or (len(row) == 2 and _BULLET.match(row[0])) for row in rows):
        emphasised = len(rows) == 1 and _is_emphasised(list(table.children))
        out.extend(_Raw(row[-1], "text", emphasised) for row in rows)
    elif len(rows) == 1 and _ITEM.match(" ".join(rows[0])):
        out.append(_Raw(" ".join(rows[0]), "text", True))
    else:
        out.append(_Raw("\n".join(" | ".join(row) for row in rows), "table"))


def _join_symbols(cells: list[str]) -> list[str]:
    """Filings put "$", "%" and ")" in cells of their own. Put them back beside their number."""
    joined: list[str] = []
    for cell in cells:
        if (joined and cell in ("%", ")", ")%", "pts")) or (joined and joined[-1] in ("$", "€", "£", "¥")):
            joined[-1] += cell
        else:
            joined.append(cell)
    return joined


def _drop_furniture(raw: list[_Raw]) -> list[_Raw]:
    """Remove page numbers and the headers and footers that repeat on every page."""

    def shape(item: _Raw) -> str | None:
        """What a short line looks like with its numbers masked. Sentences are never furniture."""
        if len(item.text) >= 90 or _ENDS_SENTENCE.search(item.text):
            return None
        return re.sub(r"\d+", "#", item.text.lower())

    shapes = Counter(shape(r) for r in raw)
    # Some filings print "Item 1A" on top of every page of that section.
    labels = Counter(r.text.lower() for r in raw if _BARE_ITEM.match(r.text))
    return [
        r
        for r in raw
        if not _FURNITURE.match(r.text)
        and (shape(r) is None or shapes[shape(r)] < 20)
        and labels[r.text.lower()] < 3
    ]


def _join_split_paragraphs(raw: list[_Raw]) -> list[_Raw]:
    """Rejoin paragraphs that a page break cut in two."""
    joined: list[_Raw] = []
    for item in raw:
        previous = joined[-1] if joined else None
        if (
            previous is not None
            and previous.kind == item.kind == "text"
            and previous.emphasised == item.emphasised
            and len(previous.text) > 60
            and not _ENDS_SENTENCE.search(previous.text)
            and (item.text[0].islower() or (len(previous.text) > 200 and item.text[0].isalnum()))
        ):
            previous.text += " " + item.text
        else:
            joined.append(item)
    return joined


def _label(raw: list[_Raw]) -> list[Block]:
    starts: list[tuple[int, str]] = []
    for position, item in enumerate(raw):
        match = _ITEM.match(item.text) if item.kind == "text" and len(item.text) < 200 else None
        section = re.sub(r"\s", "", match.group(1)).upper() if match else ""
        if section and not (starts and starts[-1][1] == section):  # a repeated label is not a new section
            starts.append((position, section))

    # The table of contents lists every item too, so keep the longest stretch for each one.
    best: dict[str, tuple[int, int, int]] = {}
    for number, (start, item_number) in enumerate(starts):
        end = starts[number + 1][0] if number + 1 < len(starts) else len(raw)
        size = sum(len(r.text) for r in raw[start:end])
        if item_number not in best or size > best[item_number][0]:
            best[item_number] = (size, start, end)

    blocks: list[Block] = []
    for item_number, (_, start, end) in sorted(best.items(), key=lambda entry: entry[1][1]):
        heading = ""
        for item in raw[start + 1 : end]:
            label = _ITEM.match(item.text) if item.kind == "text" and len(item.text) < 200 else None
            if label:
                continue
            if item.emphasised and len(item.text) < 600:
                heading = item.text
            blocks.append(Block(len(blocks), item_number, heading, item.kind, item.text))
    return blocks

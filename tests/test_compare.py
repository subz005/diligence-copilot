from __future__ import annotations

import pytest

from conftest import FakeModels
from diligence_copilot.compare import Change, compare, diff_words
from diligence_copilot.filing import Block

CUSTOMERS = "We depend on a small number of customers, and losing one of them could reduce our revenue."
STAFF = "Our success depends on hiring skilled engineers, and competition for them is intense everywhere."
SUPPLY = "A shortage of components from our suppliers could delay shipments and harm our results."
QUAKE = "Our head office sits near a major fault line, so an earthquake might stop our operations."


def blocks(*texts: str, section: str = "1A") -> list[Block]:
    return [Block(n, section, "", "text", text) for n, text in enumerate(texts)]


def run(old: list[Block], new: list[Block]) -> list[Change]:
    return compare(old, new, "1A", FakeModels().embed)


def test_identical_filings_have_no_changes() -> None:
    assert run(blocks(CUSTOMERS, STAFF), blocks(CUSTOMERS, STAFF)) == []


def test_changing_the_order_is_not_a_change() -> None:
    assert run(blocks(CUSTOMERS, STAFF, SUPPLY), blocks(SUPPLY, CUSTOMERS, STAFF)) == []


def test_added_and_dropped_paragraphs() -> None:
    changes = run(blocks(CUSTOMERS, STAFF), blocks(CUSTOMERS, QUAKE))
    assert {(c.kind, (c.new or c.old).text) for c in changes} == {("added", QUAKE), ("dropped", STAFF)}  # type: ignore[union-attr]


def test_rewording_shows_exactly_what_moved() -> None:
    new = SUPPLY.replace("delay shipments", "halt production")
    (change,) = run(blocks(CUSTOMERS, SUPPLY), blocks(CUSTOMERS, new))
    assert change.kind == "reworded"
    assert [(p.op, p.text) for p in change.pieces if p.op != "same"] == [
        ("dropped", "delay shipments"),
        ("added", "halt production"),
    ]


def test_rolled_dates_are_not_reported() -> None:
    old = "In fiscal year 2024 our largest customer bought a large share of the products that we sold."
    assert run(blocks(old), blocks(old.replace("2024", "2025"))) == []


def test_a_changed_figure_is_reported() -> None:
    old = "Our largest customer bought 12% of the products that we sold during the whole fiscal year."
    (change,) = run(blocks(old), blocks(old.replace("12%", "19%")))
    assert change.kind == "reworded"


def test_text_moved_from_another_section_is_not_new() -> None:
    old = blocks(CUSTOMERS) + blocks(QUAKE, section="2")
    assert run(old, blocks(CUSTOMERS, QUAKE)) == []


def test_text_moved_into_the_middle_of_another_paragraph_is_not_dropped() -> None:
    changes = run(blocks(CUSTOMERS, STAFF), blocks(f"{CUSTOMERS} {STAFF}"))
    assert "dropped" not in {c.kind for c in changes}


def test_a_risk_that_came_true_is_flagged_and_listed_first() -> None:
    old = "New export rules could restrict our sales to customers in China and reduce our revenue."
    new = "New export rules have restricted our sales to customers in China and reduced our revenue."
    changes = run(blocks(old, STAFF, CUSTOMERS), blocks(new, STAFF.replace("intense", "fierce"), CUSTOMERS))
    assert [c.became_real for c in changes] == [True, False]


def test_a_risk_that_was_already_real_is_not_flagged() -> None:
    old = "Export rules have restricted our sales to customers in China and could reduce our revenue."
    (change,) = run(blocks(old), blocks(old.replace("in China", "in China and Russia")))
    assert not change.became_real


def test_first_mentions_are_names_the_old_report_never_used() -> None:
    old = blocks(CUSTOMERS) + blocks("We sell in Germany.", section="1")
    new = blocks(CUSTOMERS, "New tariffs in Germany and Vietnam would raise the cost of our products a lot.")
    (change,) = run(old, new)
    assert change.first_mentions == ["Vietnam"]


def test_months_are_not_names() -> None:
    old = blocks("Our systems may be attacked, and an attack could harm our business and our customers.")
    new = blocks(
        "Our systems may be attacked, and an attack could harm our business and our customers. "
        "An attack in March reached our office in Rotterdam."
    )
    (change,) = run(old, new)
    assert change.first_mentions == ["Rotterdam"]


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("may also encourage", "has encouraged", True),
        ("could also", "has and could in the future", True),
        ("may also be", "is", True),
        ("may", "will", False),
        ("may", "could", False),
        ("may", "has not and may not", False),
        ("has had to and could", "has had to and may", False),
        ("that may be in place pays", "that were in place pays", False),
        ("adds costs. Others may push", "adds costs to us. Rivals are pushing", False),
    ],
)
def test_wording_that_says_a_risk_is_now_happening(before: str, after: str, expected: bool) -> None:
    text = (
        "The government of a large market {} customers there to buy from our local competitors instead of us."
    )
    (change,) = run(blocks(text.format(before)), blocks(text.format(after)))
    assert change.became_real is expected


def test_changed_percentages_rank_above_small_edits() -> None:
    old = blocks(
        "We sell our products in many countries and earned 53% of our revenue outside the United States.",
        "We depend on skilled people and it is hard to attract and keep them in a very competitive market.",
    )
    new = blocks(
        "We depend on talented people and it is difficult to attract or keep them in a very busy market.",
        "We sell our products in many countries and earned 31% of our revenue outside the United States.",
    )
    assert "31%" in run(old, new)[0].pieces[2].text


def test_compounds_are_not_names() -> None:
    old = blocks("We sell our products in China and in many other countries around the whole world.")
    new = blocks(
        "We sell our products, including China-specific ones from Acme, in many countries around the world."
    )
    (change,) = run([*old, *blocks("China is large.", section="1")], new)
    assert change.first_mentions == ["Acme"]


def test_an_edit_repeated_in_the_summary_is_listed_once() -> None:
    text = "Long manufacturing lead times and uncertain supply and {} availability could harm our results."
    old, new = text.format("component"), text.format("capacity")
    assert len(run(blocks("• " + old, old), blocks("• " + new, new))) == 1


def test_the_redline_rebuilds_both_versions() -> None:
    old, new = "the quick brown fox jumps over a lazy dog today", "a quick red fox leaps over the lazy dog"
    pieces = diff_words(old, new)
    assert " ".join(p.text for p in pieces if p.op != "added") == old
    assert " ".join(p.text for p in pieces if p.op != "dropped") == new

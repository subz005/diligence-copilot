from __future__ import annotations

from diligence_copilot.filing import parse_filing

BOLD = 'style="font-weight:700"'


def page(body: str) -> str:
    return f"<html><head><title>x</title></head><body>{body}</body></html>"


def filler(count: int = 3) -> str:
    return "".join(
        f"<p>Filler paragraph number {n} with enough words to count as text.</p>" for n in range(count)
    )


def test_sections_come_from_the_body_not_the_table_of_contents() -> None:
    blocks = parse_filing(
        page(
            "<p>Item 1. Business</p><p>Item 1A. Risk Factors</p>"
            f"<p>Item 1. Business</p>{filler()}<p>Item&nbsp;1A. Risk Factors</p><p>We may lose customers.</p>"
        )
    )
    assert [b.text for b in blocks if b.section == "1A"] == ["We may lose customers."]
    assert len([b for b in blocks if b.section == "1"]) == 3


def test_headings_are_attached_to_what_follows() -> None:
    blocks = parse_filing(
        page(
            f"<p>Item 1A. Risk Factors</p><div><span {BOLD}>Supply risks</span></div>"
            "<p>Parts may run short.</p>"
        )
    )
    assert blocks[-1].heading == "Supply risks"


def test_partly_bold_text_is_not_a_heading() -> None:
    blocks = parse_filing(
        page("<p>Item 1A. Risk Factors</p><p><b>Note.</b> Parts may run short.</p><p>Next one.</p>")
    )
    assert [b.heading for b in blocks] == ["", ""]


def test_text_split_across_spans_keeps_its_spacing() -> None:
    blocks = parse_filing(
        page("<p>Item 3. Legal</p><p><span>We </span><span>may</span><span>, or not.</span></p>")
    )
    assert blocks[0].text == "We may, or not."


def test_a_page_break_inside_a_paragraph_is_repaired() -> None:
    first = "Our business depends on suppliers in several countries, and a shortage of parts could"
    blocks = parse_filing(
        page(
            f"<p>Item 1A. Risk Factors</p><p>{first}</p>"
            "<div>17</div><p>Table of Contents</p><p>hurt our sales.</p>"
        )
    )
    assert [b.text for b in blocks] == [f"{first} hurt our sales."]


def test_section_names_printed_on_every_page_do_not_split_the_section() -> None:
    first = "Our business depends on suppliers in several countries, and a shortage of parts could"
    header = "<div>21</div><p>PART I</p><p>Item 1A</p>"
    blocks = parse_filing(
        page(
            f"<p>Item 1A</p><p>ITEM 1A. RISK FACTORS</p><p>We may lose customers.</p>{header}<p>{first}</p>"
            f"{header}<p>hurt our sales.</p>{header}<p>We may be sued.</p>"
            "<p>PART I, II</p><p>Item 1B, 1C</p><p>ITEM 1B. UNRESOLVED STAFF COMMENTS</p><p>None.</p>"
        )
    )
    assert [(b.section, b.text) for b in blocks] == [
        ("1A", "We may lose customers."),
        ("1A", f"{first} hurt our sales."),
        ("1A", "We may be sued."),
        ("1B", "None."),
    ]


def test_a_page_break_inside_a_bold_paragraph_is_repaired() -> None:
    first = "These risks could harm our business, results and reputation, which could cause our stock"
    blocks = parse_filing(
        page(f"<p>Item 1A. Risk Factors</p><p><b>{first}</b></p><div>17</div><p><b>price to decline.</b></p>")
    )
    assert [b.text for b in blocks] == [f"{first} price to decline."]


def test_a_page_break_before_a_capital_letter_is_repaired() -> None:
    first = (
        "We described the attack on our email systems, " * 5 + "in a report to the Securities and Exchange"
    )
    blocks = parse_filing(page(f"<p>Item 1A. Risk Factors</p><p>{first}</p><p>Commission in January.</p>"))
    assert [b.text for b in blocks] == [f"{first} Commission in January."]


def test_repeated_page_footers_are_dropped() -> None:
    pages = "".join(
        f"<p>Risk number {n} is described here.</p><p>Acme Inc. | Form 10-K | {n}</p>" for n in range(25)
    )
    blocks = parse_filing(page(f"<p>Item 1A. Risk Factors</p>{pages}"))
    assert not [b for b in blocks if "Form 10-K" in b.text]
    assert len(blocks) == 25


def test_tables_keep_symbols_with_their_numbers() -> None:
    table = (
        "<table><tr><td></td><td>2025</td><td>2024</td></tr>"
        "<tr><td>Net sales</td><td>$</td><td>1,200</td><td>$</td><td>1,000</td></tr>"
        "<tr><td>Loss</td><td>(5</td><td>)</td><td>3</td><td>%</td></tr></table>"
    )
    blocks = parse_filing(page(f"<p>Item 7. Discussion</p>{table}"))
    assert blocks[0].kind == "table"
    assert blocks[0].text == "2025 | 2024\nNet sales | $1,200 | $1,000\nLoss | (5) | 3%"


def test_bullets_laid_out_as_tables_are_text() -> None:
    table = "<table><tr><td>•</td><td>loss of key staff;</td></tr></table>"
    blocks = parse_filing(page(f"<p>Item 1A. Risk Factors</p>{table}"))
    assert (blocks[0].kind, blocks[0].text) == ("text", "loss of key staff;")


def test_hidden_and_machine_readable_parts_are_ignored() -> None:
    blocks = parse_filing(
        page(
            "<div style='display: none'>hidden facts</div><ix:header>0001</ix:header>"
            "<p>Item 1A. Risk Factors</p><p>Visible <!-- a comment -->text.</p>"
        )
    )
    assert [b.text for b in blocks] == ["Visible text."]

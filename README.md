# What did they change?

Every year a listed company reprints its list of risks, dozens of pages of it, mostly word for word. The
sentence that matters is the one that changed: "a breach could happen" becoming "a breach happened", or a
warning that quietly disappears. Professional investors pay for tools that point this out. Small investors
are left to read two long documents side by side.

This project compares a company's two latest annual reports (10-K) and lists what was **added, dropped or
reworded** in the risk factors, in the filing's own words. You can also ask questions, and every answer
comes with the lines that back it.

It runs on a laptop without a graphics card, uses only free models, and needs no paid account.

## Run it

You need Python 3.12 or newer.

```
pip install -e .
```

Save the annual reports listed in [`data/companies.yaml`](data/companies.yaml) from your browser, keeping
the suggested file names, then collect them:

```
python scripts/fetch_filings.py --from ~/Downloads
```

Compare and index them, and open the site at http://127.0.0.1:8700:

```
diligence-copilot build
diligence-copilot serve
```

The comparison needs nothing else. To ask questions, copy `.env.example` to `.env` and point it at any
server with an OpenAI-style API, such as llama.cpp or Ollama on your own computer.

## How it works

**Finding the changes uses no language model**, so nothing in the list can be made up.

1. The filing's HTML is turned into sections, headings, paragraphs and tables. Paragraphs cut by a page
   break are joined again, and page footers are removed.
2. Word-for-word copies are set aside. The other paragraphs are matched to last year's by meaning and by
   shared wording, choosing the best overall set of pairs.
3. A paragraph that only moved, even from another section, is not reported as new. Dates that only rolled
   forward are not reported either.
4. Two signals move a change up the list: a risk described as possible last year and as happening now, and
   names the other report never mentions.

**Answers are checked before you see them.**

1. Search combines keywords (BM25) and meaning (embeddings), and a second model reorders the best results.
2. The language model gets numbered lines and must say which ones back each statement. It never writes a
   quotation itself, so a quotation can't be altered.
3. A statement is removed if it contains a number that isn't in those lines, or if a separate entailment
   model disagrees that they support it. Lines that don't help are dropped from the sources.

## Limits

- Only the risk factors section is compared. Questions search the whole report.
- "Now happening" is a wording rule ("could" becoming "has"). It can miss cases and raise false alarms.
- The entailment check is itself a model and can be wrong. That is why the quoted lines are always shown.
- It is a reading aid, not investment advice. The filings are the only authority.

## Tests

```
pip install -e ".[dev]"
pytest
```

The tests replace the neural models with small stand-ins, so they run in seconds. `eval/changes.py` measures
the comparison with the real models, by planting known edits in real filings and counting how many it finds.

## License

[MIT](LICENSE). The filings belong to the companies that wrote them and are not included.

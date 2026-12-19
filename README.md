# What did they change?

Every year a listed company reprints its list of risks, dozens of pages of it, mostly word for word. The
sentence that matters is the one that changed: "a breach could happen" becoming "a breach happened", or a
warning that quietly disappears. Professional investors pay for tools that point this out. Small investors
are left to read two long documents side by side.

This project compares a company's two latest annual reports (10-K) and lists what was **added, dropped or
reworded** in the risk factors, in the filing's own words. You can also ask questions, and every answer
comes with the lines that back it.

![Microsoft's changes: "Malicious actors may employ the supply chain" became "have and may continue to exploit"](docs/changes.jpg)

Some of what it finds in the latest reports of five companies:

- **NVIDIA** now says China's government "has encouraged" customers to buy from local competitors. A year
  earlier, it "may also encourage" them.
- **Microsoft** added a passage on getting enough electricity for its datacentres.
- **Tesla** dropped its passage on environmental and social (ESG) scrutiny.

It runs on a laptop without a graphics card, uses only free models, and needs no paid account.

## Run it

You need Python 3.12 or newer.

```
pip install -c constraints.txt -e .
```

Save the annual reports listed in [`data/companies.yaml`](data/companies.yaml) from your browser,
then collect them. You can start with any company whose two reports you have:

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
4. Entailment models can't read tables, so a figure from a table must sit in a row about the same subject
   and in the column of the year the statement names.

## How well it works

Measured on the two latest reports of NVIDIA, Microsoft, Tesla, Meta and Amazon.

**Finding changes.** `eval/changes.py` plants 300 known edits in real risk sections.

| Planted edit | Found | Correct when reported |
|---|---|---|
| Paragraph added | 96% | 100% |
| Paragraph dropped | 97% | 100% |
| Paragraph reworded | 100% | 99% |

Planted edits are tidier than what lawyers do, so read these as an upper bound.

**Search.** `eval/search.py` asks 29 questions written in everyday words and checks whether the right passage
is in the top five, which is all the language model gets to see.

| Search | Right passage in the top 5 | Mean rank score (MRR) |
|---|---|---|
| Keywords | 52% | 0.37 |
| Meaning | 62% | 0.50 |
| Both | 69% | 0.53 |
| Both, then reranked | **72%** | **0.66** |

**Answers.** `eval/answers.py` asks those 29 questions and 14 that the reports can't answer, using Qwen3.5 2B,
a small model running on an 8 GB laptop. A question took 28 seconds in the middle case.

| | Result |
|---|---|
| Answerable: right | 17 of 29 |
| Answerable: said it found nothing | 9 of 29 |
| Answerable: off topic | 3 of 29 |
| Unanswerable: correctly said it found nothing | 14 of 14 |

Of the 40 statements it showed, I found one to be false: it gave the effect of Irish tax as Ireland's tax
rate. Table rows can no longer back a claim about causes, which rules out that mistake. The run was not
repeated after that change. The checks had removed 19 other statements.

It is built to stay silent rather than guess, and with a model this small it often does. The questions were
also used while fixing problems, so expect somewhat lower scores on new companies.

## Limits

- Only the risk factors section is compared. Questions search the whole report.
- "Now happening" is a wording rule ("could" becoming "has"). It can miss cases and raise false alarms.
  An earlier version was right only 4 times out of 8 on companies it hadn't been tuned on. After tightening,
  all 10 flags it raises on these five companies look right, but that is the data it was tightened on.
- Search struggles when your words differ from the report's, such as "workers" for "employees".
- The entailment check is itself a model and can be wrong. That is why the quoted lines are always shown.
- It is made for your own computer. There are no accounts, so anyone who can open the site can use your language
  model. Each visitor can ask one question at a time and 20 in ten minutes, and the site answers four at once.
  Visitors are told apart by address. Behind a proxy on another machine, set `FORWARDED_ALLOW_IPS` to its address.
- It is a reading aid, not investment advice. The filings are the only authority.

## Tests

```
pip install -c constraints.txt -e ".[dev]"
pytest
```

The tests replace the neural models with small stand-ins, so they run in seconds. The scripts in `eval/` use
the real models and the filings you collected.

## License

[MIT](LICENSE). The filings belong to the companies that wrote them and are not included.

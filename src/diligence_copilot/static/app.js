"use strict";

// Text from filings and from the model is only ever added as text, never as HTML.

const PAGE = 15;
const LONG_RUN = 40; // unchanged words shown before the middle is folded away
const $ = (selector) => document.querySelector(selector);

let company = null;
let filter = "all";
let shown = PAGE;

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function button(text, className, onClick) {
  const node = el("button", text, className);
  node.type = "button";
  node.addEventListener("click", onClick);
  return node;
}

async function api(path, options) {
  const response = await fetch(`/api${path}`, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : "Something went wrong. Try again.");
  return body;
}

const FILTERS = [
  ["all", "All changes", () => true],
  ["became_real", "Now happening", (c) => c.became_real],
  ["added", "Added", (c) => c.kind === "added"],
  ["dropped", "Dropped", (c) => c.kind === "dropped"],
  ["reworded", "Reworded", (c) => c.kind === "reworded"],
];

function plural(count, one, many) {
  return `${count} ${count === 1 ? one : many}`;
}

function formatDate(iso) {
  return new Date(`${iso}T00:00:00`).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
}

function reportLink(filing) {
  const link = el("a", `year ended ${formatDate(filing.period_end)}`);
  link.href = filing.url;
  link.target = "_blank";
  link.rel = "noopener";
  return link;
}

function showHeadline() {
  const c = company;
  $("#headline").textContent =
    `${c.name} added ${plural(c.added, "risk passage", "risk passages")}, dropped ${c.dropped} and reworded ${c.reworded}.`;
  $("#reports").replaceChildren(
    "Comparing the ", reportLink(c.new_year), " with the ", reportLink(c.old_year),
    `. ${plural(c.unchanged, "passage is", "passages are")} word for word the same.`,
  );
}

function showFilters() {
  $("#filters").replaceChildren(...FILTERS.map(([name, label, test]) => {
    const count = company.changes.filter(test).length;
    const node = button(`${label} (${count})`, "", () => {
      filter = name;
      shown = PAGE;
      showFilters();
      showChanges();
      $("#filters [aria-pressed=true]").focus();
    });
    node.setAttribute("aria-pressed", String(filter === name));
    node.disabled = count === 0;
    return node;
  }));
}

/** The redline. Long unchanged stretches are folded so the edits stand out. */
function redline(change, folded) {
  const text = el("p", undefined, "filing");
  change.pieces.forEach((piece, position) => {
    const words = piece.text.split(" ");
    if (position > 0) text.append(" ");
    if (piece.op === "added") {
      text.append(change.kind === "added" ? piece.text : el("ins", piece.text));
    } else if (piece.op === "dropped") {
      text.append(el("del", piece.text));
    } else if (folded && words.length > LONG_RUN) {
      const first = position === 0;
      const last = position === change.pieces.length - 1;
      if (!first) text.append(words.slice(0, 12).join(" "), " ");
      text.append(el("span", "[…]", "skip"));
      if (!last) text.append(" ", words.slice(-12).join(" "));
    } else {
      text.append(piece.text);
    }
  });
  return text;
}

const KINDS = { added: "Added this year", dropped: "Dropped this year", reworded: "Reworded" };

function changeItem(change) {
  const item = el("li");
  const kind = el("p", undefined, "kind");
  kind.append(el("strong", KINDS[change.kind]));
  if (change.became_real) kind.append(". Last year this was only a possibility; now it is described as happening");
  if (change.first_mentions.length) {
    kind.append(`. ${change.kind === "dropped" ? "No longer mentioned anywhere" : "First mention of"}: ${change.first_mentions.slice(0, 6).join(", ")}`);
  }
  item.append(kind);
  if (change.heading) item.append(el("h2", change.heading));

  let folded = true;
  let text = redline(change, folded);
  item.append(text);

  const actions = el("div", undefined, "actions");
  const canFold = change.pieces.some((p) => p.op === "same" && p.text.split(" ").length > LONG_RUN);
  if (canFold) {
    const toggle = button("Show full passage", "link", () => {
      folded = !folded;
      const next = redline(change, folded);
      text.replaceWith(next);
      text = next;
      toggle.textContent = folded ? "Show full passage" : "Show only the edits";
    });
    actions.append(toggle);
  }
  const explain = button("Explain in plain words", "link", async () => {
    explain.disabled = true;
    explain.textContent = "Reading the passage…";
    const box = el("p", undefined, "explanation");
    try {
      const { explanation } = await api(`/companies/${company.ticker}/changes/${change.id}/explain`, { method: "POST" });
      box.append(explanation || "The model's explanation used a figure that isn't in the passage, so it isn't shown.");
      if (explanation) box.append(el("small", "Written by a language model. The marked text above is the filing's own."));
      explain.remove();
    } catch (error) {
      box.textContent = error.message;
      explain.disabled = false;
      explain.textContent = "Explain in plain words";
      item.querySelector(".explanation")?.remove();
    }
    item.append(box);
  });
  actions.append(explain);
  item.append(actions);
  return item;
}

function showChanges() {
  const matching = company.changes.filter(FILTERS.find(([name]) => name === filter)[2]);
  $("#changes").replaceChildren(...matching.slice(0, shown).map(changeItem));
  $("#more").hidden = matching.length <= shown;
}

$("#more").addEventListener("click", () => {
  const next = shown;
  shown += PAGE;
  showChanges();
  $("#changes").children[next]?.querySelector("button")?.focus();
});

function source(citation) {
  const box = el("details");
  box.append(el("summary", `From the ${citation.year} report`));
  const quote = el("blockquote", undefined, citation.is_table ? "table" : "");
  citation.lines.forEach((line, position) => {
    if (position > 0) quote.append(citation.is_table ? "\n" : " ");
    quote.append(position === citation.line ? el("mark", line) : line);
  });
  const where = el("p", undefined, "source");
  const link = el("a", "Open the report");
  link.href = citation.url;
  link.target = "_blank";
  link.rel = "noopener";
  where.append(`Item ${citation.section}${citation.heading ? `, under “${citation.heading.slice(0, 140)}”` : ""}. `, link);
  box.append(quote, where);
  return box;
}

$("#ask").addEventListener("submit", async (event) => {
  event.preventDefault();
  const asked = company.ticker;
  const submit = $("#ask button");
  const output = $("#answer");
  submit.disabled = true;
  output.replaceChildren(el("p", "Searching both reports and checking the answer. This can take half a minute on a laptop."));
  try {
    const answer = await api(`/companies/${asked}/ask`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question: $("#question").value }),
    });
    if (company.ticker !== asked) return;
    const parts = [];
    if (answer.statements.length) {
      const list = el("ul");
      for (const statement of answer.statements) {
        const item = el("li");
        item.append(el("p", statement.text), ...statement.citations.map(source));
        list.append(item);
      }
      parts.push(list);
    } else {
      parts.push(el("p", "I couldn't find an answer that these reports back up. Try naming a product, country or figure."));
    }
    if (answer.removed) {
      parts.push(el("p", `${plural(answer.removed, "statement was", "statements were")} left out because the quoted lines didn't support it.`, "source"));
    }
    output.replaceChildren(...parts);
  } catch (error) {
    if (company.ticker === asked) output.replaceChildren(el("p", error.message));
  } finally {
    submit.disabled = false;
  }
});

async function open(ticker) {
  company = await api(`/companies/${encodeURIComponent(ticker)}`);
  filter = "all";
  shown = PAGE;
  document.title = `${company.name}: what did they change?`;
  for (const link of document.querySelectorAll("#companies a")) {
    if (link.hash === `#${ticker}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  $("#answer").replaceChildren();
  $("#question").value = "";
  showHeadline();
  showFilters();
  showChanges();
  $("main").hidden = false;
}

function fail(error) {
  $("#problem").textContent = error.message;
  $("#problem").hidden = false;
}

async function start() {
  const companies = await api("/companies");
  $("#companies").replaceChildren(...companies.map((c) => {
    const link = el("a", c.name);
    link.href = `#${c.ticker}`;
    return link;
  }));
  const route = () => {
    const wanted = location.hash.slice(1);
    const known = companies.some((c) => c.ticker === wanted);
    return open(known ? wanted : companies[0].ticker);
  };
  window.addEventListener("hashchange", () => route().catch(fail));
  await route();
}

start().catch(fail);

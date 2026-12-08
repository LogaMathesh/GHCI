"""Render the report dict as one self-contained HTML page.

Pure functions: no file access, no clock, no randomness. Every number shown is
read from the report and formatted here; the page's script only reorders and
hides table rows. All text from the data goes through _text().
"""

from __future__ import annotations

import json
import math
import re
from difflib import SequenceMatcher
from html import escape
from itertools import groupby

from twisttest.analysis.labels import CONTROL_WARNING, REAL_DROP, REAL_GAIN
from twisttest.analysis.stats import strength_sort_key

DASH = "—"
NO_QUESTION = "question text not available (no items file)"
SECTIONS = {
    "headline": "Headline",
    "claim": "Claimed and measured",
    "twists": "Twists",
    "chart": "Drop by twist",
    "controls": "Controls",
    "noise": "Noise floor",
    "examples": "Examples",
    "validator": "Checks on the twisted questions",
    "run-details": "Run details",
    "limitations": "Limitations",
}
COLUMNS = (
    "Twist",
    "Strength",
    "Pairs",
    "Original accuracy",
    "Twisted accuracy",
    "Drop (points)",
    "Broke / fixed",
    "Chance this is just luck",
    "Verdict",
)
DROPPED = {
    "excluded_null": ("Unreadable answers", "answers we could not read, never counted as wrong"),
    "unmatched": ("Unmatched", "twisted answers with no original answer in the same run"),
    "not_passed": ("Not passed", "twisted questions that did not pass the checks"),
    "unknown_variant": (
        "Unknown variant",
        "twisted answers whose question is not in the validated file",
    ),
}

CSS = """
:root {
  color-scheme: light dark;
  --page: #ffffff; --panel: #f6f6f6; --text: #1b1b1b; --muted: #595959; --line: #d4d4d4;
  --link: #1757ac; --bar: #257de0; --bar-muted: #8a8a8a; --band: #e2e2e2; --mark: #ffe7a3;
  --red-bg: #fdecec; --red-line: #b3261e; --red-text: #7a1410;
  --amber-bg: #fff4d6; --amber-line: #9a6700; --amber-text: #5c3d00;
  --green-bg: #e7f5e9; --green-line: #1e7a34; --green-text: #0f4a1d;
}
@media (prefers-color-scheme: dark) {
  :root {
    --page: #191919; --panel: #242424; --text: #efefef; --muted: #b0b0b0; --line: #454545;
    --link: #84b9f3; --bar: #338ced; --bar-muted: #858585; --band: #363636; --mark: #5c4800;
    --red-bg: #3a1614; --red-line: #f2746a; --red-text: #ffc9c3;
    --amber-bg: #332600; --amber-line: #c99a2e; --amber-text: #f7dc94;
    --green-bg: #14301b; --green-line: #55b36b; --green-text: #bfe8c8;
  }
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
body {
  margin: 0 auto; max-width: 1120px; padding: 24px 20px 64px;
  background: var(--page); color: var(--text);
  font: 16px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
}
h1 { font-size: 1.5rem; line-height: 1.25; margin: 16px 0 8px; overflow-wrap: anywhere; }
h2 { font-size: 1.2rem; margin: 0 0 8px; }
h3 { font-size: 1rem; margin: 0 0 8px; overflow-wrap: anywhere; }
section { margin-top: 40px; }
#headline { margin-top: 0; }
p { margin: 0 0 12px; max-width: 75ch; }
a { color: var(--link); }
nav { display: flex; flex-wrap: wrap; gap: 4px 16px; font-size: 0.875rem; }
small, .muted { color: var(--muted); font-size: 0.8125rem; }
small { display: block; }
.lead { font-size: 1.25rem; line-height: 1.4; overflow-wrap: anywhere; }
.banner { margin: 0 0 8px; padding: 10px 14px; max-width: none; border-left: 4px solid; }
.banner.red { background: var(--red-bg); border-color: var(--red-line); color: var(--red-text); }
.banner.amber {
  background: var(--amber-bg); border-color: var(--amber-line); color: var(--amber-text);
}
.figures { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; }
.figure { background: var(--panel); padding: 14px 16px; }
.figure strong { display: block; font-size: 1.75rem; line-height: 1.3; }
.figures + p { margin-top: 12px; }
.scroll { overflow-x: auto; position: relative; }
table { border-collapse: collapse; font-size: 0.875rem; margin-bottom: 16px; }
.wide { width: 100%; min-width: 960px; }
th, td {
  padding: 8px 10px; text-align: left; vertical-align: top; border-bottom: 1px solid var(--line);
}
th { font-weight: 600; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
td.num small { white-space: nowrap; }
tr.family th { background: var(--panel); }
td.verdict { min-width: 210px; }
th button {
  font: inherit; color: inherit; background: none; border: 0; padding: 0; text-align: inherit;
  cursor: pointer; text-decoration: underline; text-underline-offset: 3px;
}
th[aria-sort="ascending"] button::after { content: " (low to high)"; font-weight: 400; }
th[aria-sort="descending"] button::after { content: " (high to low)"; font-weight: 400; }
.filters { display: flex; flex-wrap: wrap; gap: 8px 20px; margin-bottom: 12px; }
select { font: inherit; }
.chip {
  display: inline-block; padding: 1px 8px; border: 1px solid var(--muted); border-radius: 4px;
  font-weight: 600; white-space: nowrap;
}
.chip.red { background: var(--red-bg); border-color: var(--red-line); color: var(--red-text); }
.chip.green {
  background: var(--green-bg); border-color: var(--green-line); color: var(--green-text);
}
svg { display: block; width: 100%; min-width: 640px; height: auto; font-size: 13px; }
svg text { fill: var(--text); }
svg .tick { fill: var(--muted); font-size: 12px; }
svg .grid { stroke: var(--line); stroke-width: 1; }
svg .zero { stroke: var(--text); stroke-width: 1.5; }
svg .noise-band { fill: var(--band); }
svg .bar { fill: var(--bar-muted); }
svg .bar.clear { fill: var(--bar); }
svg .whisker { stroke: var(--text); stroke-width: 1.5; fill: none; }
svg .hit { fill: transparent; }
.card { border: 1px solid var(--line); padding: 16px; margin-bottom: 16px; }
.columns { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 20px; }
.columns > div { min-width: 0; }
.columns h4 { margin: 0 0 4px; font-size: 0.875rem; }
.question { white-space: pre-wrap; overflow-wrap: anywhere; }
mark { background: var(--mark); color: inherit; text-decoration: underline; }
pre {
  margin: 8px 0; padding: 10px; background: var(--panel); font-size: 0.8125rem;
  white-space: pre-wrap; overflow-wrap: anywhere;
}
summary { cursor: pointer; }
dl { display: grid; grid-template-columns: minmax(120px, max-content) 1fr; gap: 6px 20px; }
dt { font-weight: 600; overflow-wrap: anywhere; }
dd { margin: 0; overflow-wrap: anywhere; min-width: 0; }
.hidden-text {
  position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%);
  white-space: nowrap;
}
"""

# data-rank holds each cell's sort position, worked out in Python.
JS = """
(function () {
  var table = document.getElementById("twist-table");
  if (!table) { return; }
  var groups = Array.from(table.tBodies);
  var family = document.getElementById("filter-family");
  var verdict = document.getElementById("filter-verdict");

  function dataRows(group) { return Array.from(group.querySelectorAll("tr[data-verdict]")); }

  function filter() {
    var any = false;
    groups.forEach(function (group) {
      var shown = false;
      dataRows(group).forEach(function (row) {
        row.hidden = Boolean(family.value && family.value !== group.dataset.family) ||
          Boolean(verdict.value && verdict.value !== row.dataset.verdict);
        shown = shown || !row.hidden;
      });
      group.hidden = !shown;
      any = any || shown;
    });
    document.getElementById("no-match").hidden = any;
  }

  function sort(header) {
    var up = header.getAttribute("aria-sort") !== "ascending";
    Array.from(header.parentNode.cells).forEach(function (other) {
      other.removeAttribute("aria-sort");
    });
    header.setAttribute("aria-sort", up ? "ascending" : "descending");
    groups.forEach(function (group) {
      dataRows(group).sort(function (a, b) {
        var x = a.cells[header.cellIndex].dataset.rank;
        var y = b.cells[header.cellIndex].dataset.rank;
        if (x === "" || y === "") { return (x === "" ? 1 : 0) - (y === "" ? 1 : 0); }
        return up ? x - y : y - x;
      }).forEach(function (row) { group.appendChild(row); });
    });
  }

  Array.from(table.tHead.rows[0].cells).forEach(function (header) {
    var button = document.createElement("button");
    button.type = "button";
    button.textContent = header.textContent;
    header.textContent = "";
    header.appendChild(button);
    button.addEventListener("click", function () { sort(header); });
  });
  family.addEventListener("change", filter);
  verdict.addEventListener("change", filter);
  document.getElementById("twist-filters").hidden = false;
  filter();
})();
"""


# --- formatting -------------------------------------------------------------


def _text(value: object) -> str:
    """Escaped text for element content or a quoted attribute; a dash for None."""
    return DASH if value is None else escape(str(value), quote=True)


def _count(value: int | None) -> str:
    return DASH if value is None else f"{value:,}"


def _percent(value: float | None) -> str:
    return DASH if value is None else f"{value * 100:.1f}%"


def _points(value: float | None) -> str:
    if value is None:
        return DASH
    text = f"{value * 100:.1f}"
    return "0.0" if text == "-0.0" else text


def _name(row: dict) -> str:
    """Twist and strength, not escaped."""
    return f"{row.get('twist')} {row.get('strength')}"


def _part(report: dict, name: str) -> dict:
    return report.get(name) or {}


def _rows(report: dict, name: str) -> list[dict]:
    return report.get(name) or []


def _measured(rows: list[dict]) -> list[dict]:
    """The rows that have pairs, so there is something to report."""
    return [row for row in rows if row.get("n_pairs") and row.get("drop") is not None]


def _p_value(row: dict) -> float | None:
    """p_holm, or p_mcnemar when it was not adjusted. None without pairs, where
    the stats code's p of 1 is only a placeholder."""
    if not row.get("n_pairs"):
        return None
    return row.get("p_mcnemar") if row.get("p_holm") is None else row["p_holm"]


def format_chance(row: dict) -> str:
    """The "Chance this is just luck" text for one row."""
    p = _p_value(row)
    if p is None:
        return DASH
    text = "under 0.1%" if p < 0.001 else _percent(p)
    return text if row.get("p_holm") is not None else f"{text} (not adjusted)"


def diff_words(a: str, b: str) -> tuple[str, str]:
    """Both texts as HTML, with the words that differ wrapped in <mark>."""
    # Each piece is (whitespace before the word, word).
    pieces = [re.findall(r"(\s*)(\S+)", text) for text in (a, b)]
    words = [[word for _, word in side] for side in pieces]
    changed: tuple[set[int], set[int]] = (set(), set())
    for tag, a1, a2, b1, b2 in SequenceMatcher(None, *words, autojunk=False).get_opcodes():
        if tag != "equal":
            changed[0].update(range(a1, a2))
            changed[1].update(range(b1, b2))

    def render(side: list[tuple[str, str]], marked: set[int]) -> str:
        return "".join(
            space + (f"<mark>{_text(word)}</mark>" if i in marked else _text(word))
            for i, (space, word) in enumerate(side)
        )

    return render(pieces[0], changed[0]), render(pieces[1], changed[1])


# --- headline and banners ---------------------------------------------------


def page_title(report: dict) -> str:
    """Not escaped."""
    info = _part(report, "run_info")
    models = ", ".join(map(str, info.get("models") or []))
    return f"Twist Test report: {info.get('run_id') or models or 'run'}"


def headline(report: dict) -> str:
    """The result in one sentence, not escaped. Rows without pairs were not tested."""
    measured = _part(report, "reproduced").get("accuracy")
    if measured is None:
        return "No original results to report."
    twists = _measured(_rows(report, "twists"))
    if not twists:
        return f"No twisted results yet. We measured {_percent(measured)} on the original questions."

    claimed = _part(report, "claim").get("claimed_accuracy")
    claim = (
        "No claimed accuracy was provided." if claimed is None else f"Claimed {_percent(claimed)}."
    )
    real = [row for row in twists if row.get("label") == REAL_DROP]
    if real:
        biggest = max(real, key=lambda row: row["drop"])
        result = (
            f"Of {len(twists)} twists tested, {len(real)} showed a real drop; the biggest was "
            f"{_name(biggest)} (-{_points(biggest['drop'])} points)."
        )
    else:
        result = f"None of the {len(twists)} twists showed a clear drop under our tests."
    return f"{claim} We measured {_percent(measured)}. {result}"


def banners(report: dict) -> list[tuple[str, str]]:
    """(colour, text) of each warning to show, not escaped. Red marks a problem,
    amber a caution."""
    info = _part(report, "run_info")
    check = info.get("manifest_check") or {}
    controls = _rows(report, "controls")
    mismatched = check.get("mismatched") or []
    candidates = [
        (info.get("is_sample"), "red", "SAMPLE DATA, NOT A REAL RESULT."),
        (
            not controls,
            "amber",
            "No harmless control twists in this run, so the pipeline sanity check is missing.",
        ),
        (
            any(row.get("label") == CONTROL_WARNING for row in controls),
            "red",
            "A harmless control shows a drop, so these results may be unreliable.",
        ),
        (
            _part(report, "noise").get("available") is False,
            "amber",
            "Noise floor unavailable: needs 2 or more original runs.",
        ),
        (
            check.get("manifest_found") is False,
            "amber",
            "No run manifest found: files were not verified as one run.",
        ),
        (
            bool(mismatched),
            "red",
            f"Hash mismatch for {', '.join(map(str, mismatched))}: these files may come from "
            "different runs.",
        ),
    ]
    return [(colour, text) for shown, colour, text in candidates if shown]


def _banners_html(report: dict) -> str:
    words = {"red": "Problem", "amber": "Caution"}
    return "\n".join(
        f'<p class="banner {colour}"><strong>{words[colour]}:</strong> {_text(text)}</p>'
        for colour, text in banners(report)
    )


# --- tables -----------------------------------------------------------------


def _chip(label: str | None) -> str:
    colour = {REAL_DROP: " red", CONTROL_WARNING: " red", REAL_GAIN: " green"}.get(label, "")
    return f'<span class="chip{colour}">{_text(label)}</span>'


def _cells(row: dict) -> list[tuple[object, str, str]]:
    """(sort value, attributes, content) for each of COLUMNS."""
    pairs, drop, ci = row.get("n_pairs"), row.get("drop"), row.get("drop_ci")
    if drop is None:
        drop_range = ""
    elif row.get("no_flips"):
        drop_range = "<small>no flips</small>"
    elif ci:
        drop_range = f"<small>{_points(ci[0])} to {_points(ci[1])}</small>"
    else:
        drop_range = f"<small>{DASH}</small>"
    chance, raw_p = format_chance(row), row.get("p_mcnemar")
    if chance != DASH and raw_p is not None:
        chance += f"<small>raw p = {raw_p:.2g}</small>"
    broke, fixed = row.get("right_wrong"), row.get("wrong_right")
    number = ' class="num"'
    reason = row.get("reason")
    return [
        (str(row.get("twist")), ' scope="row"', _text(row.get("twist"))),
        (strength_sort_key(row.get("strength")), "", _text(row.get("strength"))),
        (pairs, number, _count(pairs)),
        (row.get("acc_original"), number, _percent(row.get("acc_original"))),
        (row.get("acc_twisted"), number, _percent(row.get("acc_twisted"))),
        (drop, number, _points(drop) + drop_range),
        (broke, number, f"{_count(broke)} / {_count(fixed)}"),
        (_p_value(row), number, chance),
        (
            row.get("label"),
            f' class="verdict" title="{_text(reason)}"',
            f"{_chip(row.get('label'))}<small>{_text(reason)}</small>",
        ),
    ]


def _ranks(values: list) -> list[str]:
    """Each value's position in sorted order; equal values share one, None has none."""
    order = {value: i for i, value in enumerate(sorted({v for v in values if v is not None}))}
    return ["" if value is None else str(order[value]) for value in values]


def _table(rows: list[dict], table_id: str, caption: str) -> str:
    """The result table, one <tbody> per family. The script uses the data attributes."""
    cells = [_cells(row) for row in rows]
    ranks = [_ranks([line[i][0] for line in cells]) for i in range(len(COLUMNS))]
    families = _ranks([str(row.get("family")) for row in rows])
    verdicts = _ranks([str(row.get("label")) for row in rows])

    head = "".join(
        f'<th scope="col" class="num">{name}</th>' if 2 <= i <= 7 else f'<th scope="col">{name}</th>'
        for i, name in enumerate(COLUMNS)
    )
    parts = [
        f'<div class="scroll" role="region" aria-label="{caption}" tabindex="0">',
        f'<table class="wide" id="{table_id}">',
        f"<thead><tr>{head}</tr></thead>",
    ]
    for family, group in groupby(range(len(rows)), key=lambda i: rows[i].get("family")):
        indexes = list(group)
        parts.append(f'<tbody data-family="{families[indexes[0]]}">')
        parts.append(
            f'<tr class="family"><th scope="rowgroup" colspan="{len(COLUMNS)}">'
            f"Family: {_text(family)}</th></tr>"
        )
        for i in indexes:
            line = []
            for column, (_, attributes, content) in enumerate(cells[i]):
                tag = "td" if column else "th"
                line.append(f'<{tag}{attributes} data-rank="{ranks[column][i]}">{content}</{tag}>')
            parts.append(f'<tr data-verdict="{verdicts[i]}">{"".join(line)}</tr>')
        parts.append("</tbody>")
    parts.append("</table></div>")
    return "\n".join(parts)


def _select(select_id: str, label: str, names: list[str | None]) -> str:
    """A filter whose option values are the ranks that _table() puts on the rows."""
    ranks = _ranks([str(name) for name in names])
    options = {int(rank): _text(name) for rank, name in zip(ranks, names)}
    return (
        f'<label>{label} <select id="{select_id}"><option value="">All</option>'
        + "".join(f'<option value="{rank}">{options[rank]}</option>' for rank in sorted(options))
        + "</select></label>"
    )


# --- chart ------------------------------------------------------------------


def _tick_step(span: float) -> float:
    """A round step (1, 2 or 5 times a power of ten) giving at most eight intervals."""
    power = 10.0 ** math.floor(math.log10(span / 8))
    return next(power * m for m in (1, 2, 5, 10, 20) if span / (power * m) <= 8)


def _chart_row_text(row: dict) -> str:
    """The numbers behind one bar, not escaped."""
    ci = row.get("drop_ci")
    interval = f"95% range {_points(ci[0])} to {_points(ci[1])}" if ci else "no range"
    return (
        f"{_name(row)}: drop {_points(row['drop'])} points, {interval}, "
        f"{_count(row['n_pairs'])} pairs, {row.get('label')}"
    )


def _svg(rows: list[dict], floor: float | None) -> str:
    # All values below are in points.
    extent = [0.0] + [row["drop"] * 100 for row in rows]
    extent += [end * 100 for row in rows for end in row.get("drop_ci") or ()]
    if floor is not None:
        extent += [-floor * 100, floor * 100]
    low, high = min(extent), max(extent)
    if high - low < 0.1:
        low, high = low - 1, high + 1
    step = _tick_step(high - low)
    first, last = math.floor(low / step), math.ceil(high / step)

    left, right, top, row_height, width = 230, 660, 12, 34, 800
    bottom = top + row_height * len(rows)

    def x(points: float) -> float:
        return left + (points / step - first) / (last - first) * (right - left)

    parts = [
        f'<svg viewBox="0 0 {width} {bottom + 48}" role="img" '
        'aria-label="Bar chart of the accuracy drop in points for each twist">'
    ]
    if floor is not None:
        start, end = x(-floor * 100), x(floor * 100)
        parts.append(
            f'<rect class="noise-band" x="{start:.2f}" y="{top}" width="{end - start:.2f}" '
            f'height="{bottom - top}"/>'
        )
    decimals = max(0, -math.floor(math.log10(step)))
    for tick in range(first, last + 1):
        at = x(tick * step)
        parts.append(f'<line class="grid" x1="{at:.2f}" y1="{top}" x2="{at:.2f}" y2="{bottom}"/>')
        parts.append(
            f'<text class="tick" x="{at:.2f}" y="{bottom + 18}" text-anchor="middle">'
            f"{tick * step:.{decimals}f}</text>"
        )
    parts.append(
        f'<text class="tick" x="{(left + right) / 2:g}" y="{bottom + 38}" text-anchor="middle">'
        "Drop in points (right of zero: accuracy fell)</text>"
    )

    zero = x(0)
    for i, row in enumerate(rows):
        middle = top + row_height * i + row_height // 2
        name = _name(row)
        short = name if len(name) <= 32 else name[:31] + "…"
        end = x(row["drop"] * 100)
        parts.append(f"<g><title>{_text(_chart_row_text(row))}</title>")
        parts.append(  # makes the whole row show the title on hover
            f'<rect class="hit" x="0" y="{middle - row_height // 2}" width="{width}" '
            f'height="{row_height}"/>'
        )
        parts.append(
            f'<text x="{left - 14}" y="{middle + 4}" text-anchor="end">{_text(short)}</text>'
        )
        if end != zero:
            curve = min(4.0, abs(end - zero))  # rounded at the data end, square at zero
            inner = end - curve if end > zero else end + curve
            clear = " clear" if row.get("label") in (REAL_DROP, REAL_GAIN) else ""
            parts.append(
                f'<path class="bar{clear}" d="M{zero:.2f} {middle - 8}H{inner:.2f}'
                f"Q{end:.2f} {middle - 8} {end:.2f} {middle - 8 + curve:.2f}"
                f"V{middle + 8 - curve:.2f}"
                f'Q{end:.2f} {middle + 8} {inner:.2f} {middle + 8}H{zero:.2f}Z"/>'
            )
        if row.get("drop_ci"):
            a, b = (x(value * 100) for value in row["drop_ci"])
            parts.append(
                f'<path class="whisker" d="M{a:.2f} {middle}H{b:.2f}M{a:.2f} {middle - 5}v10'
                f'M{b:.2f} {middle - 5}v10"/>'
            )
        parts.append(f'<text x="{right + 14}" y="{middle + 4}">{_text(row.get("label"))}</text></g>')
    parts.append(
        f'<line class="zero" x1="{zero:.2f}" y1="{top}" x2="{zero:.2f}" y2="{bottom}"/></svg>'
    )
    return "\n".join(parts)


# --- sections ---------------------------------------------------------------


def _claim(report: dict) -> str:
    claim, reproduced = _part(report, "claim"), _part(report, "reproduced")
    source, ci = claim.get("source"), reproduced.get("ci")
    figures = [
        (
            "Claimed",
            _percent(claim.get("claimed_accuracy")),
            f"from {_text(source)}" if source else "no claimed accuracy provided",
        ),
        (
            "Measured",
            _percent(reproduced.get("accuracy")),
            f"95% range {_percent(ci[0])} to {_percent(ci[1])}, {_count(reproduced.get('n'))} answers"
            if ci
            else f"95% range {DASH}",
        ),
    ]
    twists = _measured(_rows(report, "twists"))
    if twists:
        row = max(twists, key=lambda r: r["drop"])
        figures.append(
            (
                "Twisted, at the largest drop",
                _percent(row.get("acc_twisted")),
                f"{_text(_name(row))}: {_percent(row.get('acc_original'))} before the twist on the "
                f"same questions; verdict: {_text(row.get('label'))}",
            )
        )
    else:
        figures.append(("Twisted, at the largest drop", DASH, "no twisted results"))
    parts = ['<div class="figures">']
    parts += [
        f'<div class="figure"><span>{label}</span><strong>{value}</strong><small>{note}</small></div>'
        for label, value, note in figures
    ]
    parts.append("</div>")
    difference = claim.get("difference_vs_reproduced")
    if difference is not None:
        parts.append(f"<p>Measured minus claimed: {_points(difference)} points.</p>")
    if ci and reproduced.get("note"):
        parts.append(f'<p class="muted">About the measured range: {_text(reproduced["note"])}.</p>')
    return "\n".join(parts)


def _twists(report: dict) -> str:
    rows = _rows(report, "twists")
    if not rows:
        return "<p>No twists in this run.</p>"
    return "\n".join(
        [
            "<p>The drop is the robustness gap under our tests: original accuracy minus twisted "
            "accuracy on the same questions, with its 95% range. A negative drop means the model "
            "did better on the twisted questions. Broke / fixed counts answers that went from "
            "right to wrong and from wrong to right.</p>",
            "<p>&quot;Chance this is just luck&quot; is the p-value, adjusted for testing several "
            "twists: how often a difference at least this large would appear if the twist had no "
            "real effect.</p>",
            '<div class="filters" id="twist-filters" hidden>',
            _select("filter-family", "Family", [row.get("family") for row in rows]),
            _select("filter-verdict", "Verdict", [row.get("label") for row in rows]),
            '<span class="muted">Click a column heading to sort within each family.</span>',
            "</div>",
            _table(rows, "twist-table", "Results for each twist"),
            '<p id="no-match" hidden>No twists match these filters.</p>',
        ]
    )


def _chart(report: dict) -> str:
    rows = _measured(_rows(report, "twists"))
    if not rows:
        return "<p>No twisted results to chart.</p>"
    noise = _part(report, "noise")
    floor = noise.get("floor") if noise.get("available") else None
    key = (
        "Bars show the drop and thin lines its 95% range. Blue bars are clear changes (real drop or "
        "real gain); grey bars are not."
    )
    if floor is not None:
        key += f" The shaded band is the noise floor, {_points(floor)} points either side of zero."
    summary = ". ".join(_chart_row_text(row) for row in rows)
    return "\n".join(
        [
            f"<p>{key}</p>",
            '<div class="scroll" role="region" aria-label="Drop chart" tabindex="0">',
            _svg(rows, floor),
            f'<p class="hidden-text">{_text(summary)}.</p>',
            "</div>",
        ]
    )


def _controls(report: dict) -> str:
    rows = _rows(report, "controls")
    if not rows:
        return "<p>No control twists in this run.</p>"
    return (
        "<p>Controls are harmless changes that should not move the score. A clear drop here suggests "
        "a problem in the pipeline, so the other results may be unreliable.</p>\n"
        + _table(rows, "control-table", "Results for each control")
    )


def _noise(report: dict) -> str:
    noise = _part(report, "noise")
    floor = (
        f"{_points(noise.get('floor'))} points"
        if noise.get("available")
        else "unavailable (needs 2 or more original runs)"
    )
    parts = [
        "<p>Asking the same questions again gives slightly different scores, so a drop smaller than "
        "that spread cannot be told apart from ordinary variation.</p>",
        f"<dl><dt>Noise floor</dt><dd>{floor}</dd>"
        f"<dt>Original runs</dt><dd>{_count(noise.get('n_runs'))}</dd>"
        f"<dt>Items used</dt><dd>{_count(noise.get('items_used'))}"
        "<small>questions with a readable answer in every original run</small></dd></dl>",
    ]
    by_run = noise.get("accuracy_by_run")
    if by_run:
        lines = "".join(
            f'<tr><th scope="row">{_text(run)}</th><td class="num">{_percent(accuracy)}</td></tr>'
            for run, accuracy in by_run.items()
        )
        parts.append(
            '<table><thead><tr><th scope="col">Run</th><th scope="col" class="num">Accuracy on these '
            f"items</th></tr></thead><tbody>{lines}</tbody></table>"
        )
    return "\n".join(parts)


def _example(number: int, example: dict) -> str:
    before, after = example.get("original_question"), example.get("twisted_question")
    if before is not None and after is not None:
        before, after = diff_words(str(before), str(after))
    else:
        before, after = (NO_QUESTION if q is None else _text(q) for q in (before, after))

    def column(title: str, question: str, kind: str) -> str:
        return (
            f'<div><h4>{title}</h4><p class="question">{question}</p>'
            f"<p>Extracted answer: <strong>{_text(example.get(f'{kind}_extracted'))}</strong></p>"
            "<details><summary>Full model output</summary>"
            f"<pre>{_text(example.get(f'{kind}_output'))}</pre></details></div>"
        )

    return (
        f'<article class="card"><h3>Example {number}: {_text(example.get("item_id"))}, '
        f"run {_text(example.get('run'))}</h3>"
        f"<p>Expected answer: <strong>{_text(example.get('expected_answer'))}</strong></p>"
        f'<div class="columns">{column("Original question", before, "original")}'
        f"{column('Twisted question', after, 'twisted')}</div></article>"
    )


def _examples(report: dict) -> str:
    chosen = _part(report, "examples")
    examples, group = chosen.get("examples") or [], chosen.get("group")
    if not examples:
        return "<p>No right-to-wrong examples.</p>"
    parts = []
    if group:
        because = chosen.get("chosen_because")
        parts.append(f"<h3>{_text(_name(group))}{f' ({_text(because)})' if because else ''}</h3>")
    parts.append(
        "<p>Questions the model answered correctly until they were twisted. Changed words are "
        "highlighted and underlined.</p>"
    )
    parts += [_example(i, example) for i, example in enumerate(examples, start=1)]
    return "\n".join(parts)


def _plain_value(value: object) -> str:
    if isinstance(value, (dict, list)):
        return f"<pre>{_text(json.dumps(value, indent=2, ensure_ascii=False))}</pre>"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return _text(value)


def _validator(report: dict) -> str:
    validator = _part(report, "validator")
    counts, summary = validator.get("status_counts"), validator.get("summary")
    if counts:
        lines = "".join(
            f'<tr><th scope="row">{_text(status)}</th><td class="num">{_count(n)}</td></tr>'
            for status, n in counts.items()
        )
        table = (
            '<table><thead><tr><th scope="col">Status</th><th scope="col" class="num">Twisted '
            f"questions</th></tr></thead><tbody>{lines}</tbody></table>"
        )
    else:
        table = f"<p>Status counts: {DASH}</p>"
    if isinstance(summary, dict) and summary:
        entries = "".join(
            f"<dt>{_text(key)}</dt><dd>{_plain_value(value)}</dd>" for key, value in summary.items()
        )
        summary_html = f"<h3>Validator summary</h3><dl>{entries}</dl>"
    else:
        summary_html = f"<div>Validator summary: {_plain_value(summary)}</div>"
    return "\n".join(
        [
            "<p>Only twisted questions with the status passed are used in the results.</p>",
            table,
            summary_html,
            f"<p>Rows checked by hand: {_count(validator.get('handcheck_rows'))}</p>",
        ]
    )


def _run_details(report: dict) -> str:
    info = _part(report, "run_info")
    check, dropped = info.get("manifest_check") or {}, info.get("dropped") or {}

    def names(values: list | None) -> str:
        return _text(", ".join(map(str, values)) if values else None)

    found = check.get("manifest_found")
    entries = [
        ("Run id", _text(info.get("run_id"))),
        ("Models", names(info.get("models"))),
        ("Items", _count(info.get("n_items"))),
        ("Original runs", _count(info.get("n_original_runs"))),
        ("Twisted runs", _count(info.get("n_twisted_runs"))),
        ("Run manifest", DASH if found is None else "found" if found else "not found"),
        ("Files matching their hash", names(check.get("checked"))),
        ("Files not matching their hash", names(check.get("mismatched"))),
        ("Files with no recorded hash", names(check.get("unverified"))),
    ]
    details = "".join(f"<dt>{label}</dt><dd>{value}</dd>" for label, value in entries)
    lines = "".join(
        f'<tr><th scope="row">{label}</th><td class="num">{_count(dropped.get(key))}</td>'
        f"<td>{meaning}</td></tr>"
        for key, (label, meaning) in DROPPED.items()
    )
    return (
        f"<dl>{details}</dl>\n<h3>Left out of the results</h3>\n"
        '<div class="scroll"><table><thead><tr><th scope="col">What</th><th scope="col" class="num">'
        f'Count</th><th scope="col">Meaning</th></tr></thead><tbody>{lines}</tbody></table></div>'
    )


def _limitations(report: dict) -> str:
    limitations = _part(report, "run_info").get("limitations")
    if not limitations:
        return f"<p>{DASH}</p>"
    return "<ul>" + "".join(f"<li>{_text(text)}</li>" for text in limitations) + "</ul>"


def render_html(report: dict) -> str:
    """The whole page. Any missing or null part of the report shows as a dash or a short note."""
    title = _text(page_title(report))
    bodies = {
        "claim": _claim,
        "twists": _twists,
        "chart": _chart,
        "controls": _controls,
        "noise": _noise,
        "examples": _examples,
        "validator": _validator,
        "run-details": _run_details,
        "limitations": _limitations,
    }
    links = "".join(f'<a href="#{key}">{SECTIONS[key]}</a>' for key in bodies)
    sections = "\n".join(
        f'<section id="{key}" aria-labelledby="{key}-title">\n'
        f'<h2 id="{key}-title">{SECTIONS[key]}</h2>\n{body(report)}\n</section>'
        for key, body in bodies.items()
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{CSS}</style>
</head>
<body>
<header>
{_banners_html(report)}
<h1>{title}</h1>
</header>
<main>
<section id="headline" aria-label="{SECTIONS['headline']}">
<p class="lead">{_text(headline(report))}</p>
</section>
<nav aria-label="Sections">{links}</nav>
{sections}
</main>
<script>{JS}</script>
</body>
</html>
"""

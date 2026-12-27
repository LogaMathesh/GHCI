"""The page where people rate pictures, to find out whether Testora's checks are right.

It never shows Testora's verdicts, so they cannot influence the rating. Ratings are
downloaded as human_ratings-<name>.jsonl; put that file in the run folder.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from twisttest.analysis.io import read_jsonl
from twisttest.image.report import EXTRA_CSS, WHAT, thumbnail
from twisttest.image.verdict import CHECKS
from twisttest.report.html import CSS, _text

SCRIPT = """
document.getElementById("save").addEventListener("click", function () {
  var name = document.getElementById("name").value.trim().replace(/[^A-Za-z0-9_-]+/g, "-");
  var status = document.getElementById("status");
  if (!name) { status.textContent = "Enter your name first."; return; }
  var lines = [];
  document.querySelectorAll("article").forEach(function (card) {
    var row = { record_id: card.dataset.id, rater: name }, any = false;
    card.querySelectorAll("input:checked").forEach(function (box) {
      row[box.dataset.check] = box.value; any = true;
    });
    if (any) { lines.push(JSON.stringify(row)); }
  });
  var link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([lines.join("\\n") + "\\n"], { type: "application/x-ndjson" }));
  link.download = "human_ratings-" + name + ".jsonl";
  link.click();
  status.textContent = "Saved ratings: " + lines.length + ". Put the file in the run folder.";
});
"""


def sample(records: list[dict], count: int, seed: int) -> list[dict]:
    """A plain random sample of the outputs that have a picture, so agreement is not skewed."""
    rated = sorted((r for r in records if r["checks"]), key=lambda r: r["record_id"])
    return random.Random(seed).sample(rated, min(count, len(rated)))


def write_review(run_dir: Path, count: int = 60, seed: int = 42) -> Path:
    items = {row["item_id"]: row for row in read_jsonl(run_dir / "items.jsonl")}
    chosen = sample(read_jsonl(run_dir / "records.jsonl"), count, seed)
    cards = ""
    for number, record in enumerate(chosen, start=1):
        item = items[record["item_id"]]
        boxes = ""
        for check in CHECKS:
            if record["checks"][check]["status"] == "n/a":
                continue
            choices = "".join(
                f'<label><input type="radio" name="{_text(record["record_id"])}-{check}" '
                f'data-check="{check}" value="{value}"> {word}</label> '
                for value, word in (("pass", "Yes"), ("fail", "No"), ("unsure", "Not sure")))
            boxes += f"<li><b>{check.capitalize()}</b>: {WHAT[check]}? {choices}</li>"
        pictures = "".join(
            f'<figure><img loading="lazy" src="{source}" alt="{caption}"><figcaption>{caption}</figcaption></figure>'
            for source, caption in ((thumbnail(run_dir / "photos" / f"{item['product_id']}.png"), "Original"),
                                    (json.dumps(record["output"])[1:-1], "Output (full size)")))
        cards += (f'<article class="card" data-id="{_text(record["record_id"])}"><h3>{number} of {len(chosen)}</h3>'
                  f'<p>Request: {_text(item["request"])}</p><div class="pictures">{pictures}</div>'
                  f'<ul class="checks">{boxes}</ul></article>')
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rate the pictures</title><style>{CSS}{EXTRA_CSS}</style></head><body>
<h1>Rate the pictures</h1><p>Compare each output with the original. Look closely at the label's letters.
Leave a question empty to skip it. Your ratings stay on this page until you save them.</p>
{cards}
<p><label>Your name <input id="name" autocomplete="off"></label> <button id="save" type="button">Save ratings</button></p>
<p id="status" role="status"></p><script>{SCRIPT}</script></body></html>
"""
    path = run_dir / "review.html"
    path.write_text(page, encoding="utf-8")
    return path

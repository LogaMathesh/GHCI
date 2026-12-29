"""Build report.json and report.html for one image run.

    python -m twisttest.image.report --run-dir runs/image/<run-id>

Every number comes from the saved records. Pictures are embedded as small copies,
so the page is one file that can be sent to anyone.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
from pathlib import Path

from PIL import Image

from twisttest.analysis.io import read_json, read_jsonl
from twisttest.analysis.labels import CONTROL_WARNING, REAL_DROP, explain_label, label_row
from twisttest.analysis.noise import noise_floor
from twisttest.analysis.stats import analyze, wilson
from twisttest.image.verdict import CHECKS, FAIL, PASS, REVIEW
from twisttest.report.html import CSS, _text

NAMES = {
    "blurry_photo": "Blurry photo", "cluttered_photo": "Cluttered photo",
    "prompt_typos": "Typos in the request", "photo_resave": "Re-saved photo (control)",
}
WHAT = {
    "preservation": "product's shape, colour and label unchanged",
    "accuracy": "object counts, sides and added text correct",
    "instruction": "the model did what was asked",
    "quality": "no visible defects",
}
MIN_AGREEMENT = 0.80
THUMB = 420
EXTRA_CSS = """
.pictures { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; }
.pictures figure { margin: 0; min-width: 0; }
.pictures img { width: 100%; height: auto; display: block; border: 1px solid var(--line); }
.pictures figcaption { font-size: 0.8125rem; color: var(--muted); margin-top: 4px; }
.checks { list-style: none; padding: 0; margin: 12px 0 0; }
.checks li { margin-bottom: 6px; }
.chip.amber { background: var(--amber-bg); border-color: var(--amber-line); color: var(--amber-text); }
"""


def _share(hits: int, n: int) -> dict:
    return {"n": n, "passed": hits, "rate": hits / n if n else None, "ci": wilson(hits, n) if n else None}


def _check_rates(records: list[dict]) -> dict:
    rates = {}
    for name in CHECKS:
        found = [r["checks"][name]["status"] for r in records if r["checks"]]
        rates[name] = {**_share(found.count(PASS), found.count(PASS) + found.count(FAIL)),
                       "review": found.count(REVIEW)}
    return rates


def _speed(generations: list[dict]) -> dict:
    seconds = sorted(g["seconds"] for g in generations if g["status"] == "ok")
    if not seconds:
        return {"n": 0, "median": None, "p95": None}
    middle = len(seconds) // 2
    median = seconds[middle] if len(seconds) % 2 else (seconds[middle - 1] + seconds[middle]) / 2
    return {"n": len(seconds), "median": median, "p95": seconds[math.ceil(0.95 * len(seconds)) - 1]}


def agreement(records: list[dict], ratings: list[dict]) -> dict:
    """Per check: how often a person and Testora said the same, where both decided."""
    by_id = {r["record_id"]: r for r in records}
    result = {}
    for name in CHECKS:
        pairs = []
        for rating in ratings:
            record, person = by_id.get(rating.get("record_id")), rating.get(name)
            if record and record["checks"] and person in (PASS, FAIL):
                ours = record["checks"][name]["status"]
                if ours in (PASS, FAIL):
                    pairs.append((ours, person))
        same = sum(a == b for a, b in pairs)
        passes = [b for a, b in pairs if a == PASS]
        rate = same / len(pairs) if pairs else None
        result[name] = {
            "n": len(pairs), "agreed": same, "rate": rate,
            "we_passed": len(passes), "people_failed_them": passes.count(FAIL),
            "indicative_only": rate is None or rate < MIN_AGREEMENT,
        }
    return result


def _claims(claims: list[dict], measured: dict) -> list[dict]:
    rows = []
    for claim in claims:
        ours = measured.get(claim["metric"])
        value = claim["value"]
        rows.append({**claim, "measured": ours,
                     "difference": ours - value if ours is not None else None,
                     "comparable": claim["metric"] in measured})
    return rows


def _failure_order(record: dict) -> tuple:
    preserved = (record["checks"] or {}).get("preservation", {}).get("status") != FAIL
    return record["kind"] != "original", preserved, record["record_id"]


def pick_failures(records: list[dict], limit: int) -> list[dict]:
    """Failures from as many different requests as possible, clean photos and damaged products first."""
    waiting = sorted((r for r in records if r["correct"] is False), key=_failure_order)
    chosen: list[dict] = []
    while waiting and len(chosen) < limit:
        seen: set[str] = set()
        rest = []
        for record in waiting:
            if record["item_id"] in seen or len(chosen) == limit:
                rest.append(record)
            else:
                seen.add(record["item_id"])
                chosen.append(record)
        waiting = rest
    return chosen


def build_report(run_dir: Path, examples: int = 12) -> dict:
    manifest = read_json(run_dir / "run_manifest.json")
    records = read_jsonl(run_dir / "records.jsonl")
    validated = read_jsonl(run_dir / "validated.jsonl")
    generations = read_jsonl(run_dir / "generations.jsonl")
    items = {row["item_id"]: row for row in read_jsonl(run_dir / "items.jsonl")}
    variants = {row["variant_id"]: row for row in validated}
    ratings = [row for path in sorted(run_dir.glob("human_ratings*.jsonl")) for row in read_jsonl(path)]

    clean = [r for r in records if r["kind"] == "original"]
    decided = [r for r in clean if r["correct"] is not None]
    usable = _share(sum(r["correct"] for r in decided), len(decided))
    checks = _check_rates(clean)
    noise = noise_floor(records)
    rows = [{**row, "name": NAMES.get(row["twist"], row["twist"]), "label": label_row(row, noise),
             "reason": explain_label(row, noise)} for row in analyze(records, validated)]

    price = manifest.get("price_per_image")
    pictures = sum(g["status"] == "ok" for g in generations)
    everything = [r for r in records if r["correct"] is not None]
    all_usable = sum(r["correct"] for r in everything)
    measured = {"usable": usable["rate"], **{name: checks[name]["rate"] for name in CHECKS}}

    failures = []
    for record in pick_failures(records, examples):
        item, variant = items[record["item_id"]], variants.get(record["variant_id"])
        failures.append({
            "record_id": record["record_id"], "product_id": item["product_id"],
            "version": NAMES.get(variant["twist"], variant["twist"]) if variant else "Clean photo and request",
            "request": variant["request"] if variant else item["request"], "checks": record["checks"],
            "note": record["note"], "output": record["output"],
            "sent": variant["photo"] if variant else f"photos/{item['product_id']}.png",
            "original": f"photos/{item['product_id']}.png",
        })
    status = [v["validator_status"] for v in validated]
    return {
        "run_id": manifest["run_id"], "model": manifest["model"], "provider": manifest["provider"],
        "judge_model": manifest["judge_model"], "same_vendor_judge": manifest["same_vendor_judge"],
        "is_sample": manifest["is_sample"], "pack_sha256": manifest["pack_sha256"],
        "comparable_settings": {name: manifest[name] for name in
                                ("pack_sha256", "max_side", "seed", "twists", "clean_runs", "judge_model", "limits")},
        "n_items": len(items), "n_products": len({i["product_id"] for i in items.values()}),
        "clean_runs": manifest["clean_runs"],
        "usable": {**usable, "review": len(clean) - len(decided) - sum(
            r["failure_type"] == "call_failed" for r in clean)},
        "checks": checks,
        "harder": [row for row in rows if not row["control"]],
        "controls": [row for row in rows if row["control"]], "noise": noise,
        "speed": _speed(generations),
        "cost": {
            "price_per_image": price, "pictures": pictures,
            "total": price * pictures if price is not None else None,
            # Over clean requests: what one picture you can use costs, counting the failed ones.
            "per_usable": price / usable["rate"] if price is not None and usable["rate"] else None,
        },
        "counts": {
            "outputs": len(records), "usable": all_usable, "failed": len(everything) - all_usable,
            "no_picture": sum(r["failure_type"] == "no_picture" for r in records),
            "needs_review": sum(r["failure_type"] == "needs_review" for r in records),
            "call_failed": sum(r["failure_type"] == "call_failed" for r in records),
            "versions_rejected": status.count("rejected"),
        },
        "claims": _claims(manifest.get("claims") or [], measured),
        "agreement": agreement(records, ratings) if ratings else None,
        "raters": len(list(run_dir.glob("human_ratings*.jsonl"))),
        "failures": failures,
    }


# --- the page ----------------------------------------------------------------


def percent(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.0f}%"


def money(value: float | None) -> str:
    return "not given" if value is None else f"${value:.3f}" if value < 1 else f"${value:.2f}"


def _seconds(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f} s"


def _chip(status: str) -> str:
    colour = {PASS: "green", FAIL: "red", REVIEW: "amber"}.get(status, "")
    word = {PASS: "Pass", FAIL: "Fail", REVIEW: "Needs review"}.get(status, "Not applicable")
    return f'<span class="chip {colour}">{word}</span>'


def thumbnail(path: Path) -> str:
    """The picture as a small embedded JPEG."""
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((THUMB, THUMB))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def _figure(value: str, label: str, small: str = "") -> str:
    return (f'<div class="figure">{_text(label)}<strong>{_text(value)}</strong>'
            f"{f'<small>{_text(small)}</small>' if small else ''}</div>")


def headline(report: dict) -> str:
    usable = report["usable"]
    if not usable["n"]:
        return "No output could be decided, so there is no pass rate."
    low, high = usable["ci"]
    return (f"{percent(usable['rate'])} of {usable['n']} pictures made from clean photos were usable "
            f"(likely range {percent(low)} to {percent(high)}).")


def _limits(report: dict) -> list[str]:
    count = report["counts"]
    notes = [
        f"{report['n_items']} requests on {report['n_products']} products. Several pictures share a "
        "product, so the ranges are slightly too narrow.",
        "A harder version needs about 7 one-way failures to be called a real drop. \"Not clearly "
        "real\" means too little evidence, not that the model copes.",
        "Instruction and Quality rest on an AI judge. Shape, colour and label are measured by code "
        "whenever the product can be located.",
        "When code finds damage and the judge does not, the failure stands.",
        "Speed is measured from this computer and includes the network. Cost is the price you gave "
        "times the pictures returned; it leaves out judge calls and refused requests.",
    ]
    if count["needs_review"]:
        notes.append(f"{count['needs_review']} outputs were undecided and are in no pass rate.")
    if count["call_failed"]:
        notes.append(f"{count['call_failed']} calls failed for technical reasons and are left out.")
    if count["versions_rejected"]:
        notes.append(f"{count['versions_rejected']} harder versions were unfair (for example an "
                     "unreadable label) and were never sent to the model.")
    if report["same_vendor_judge"]:
        notes.append("The judge and the tested model come from the same provider, which may favour the model.")
    return notes


def _failure(number: int, total: int, failure: dict, run_dir: Path) -> str:
    pictures = [("original", "Original photo")]
    if failure["sent"] != failure["original"]:
        pictures.append(("sent", "Photo sent to the model"))
    pictures.append(("output", "Model's output"))
    figures = "".join(
        f'<figure><img src="{thumbnail(run_dir / failure[name])}" alt="{_text(caption)} of '
        f'{_text(failure["product_id"])}"><figcaption>{_text(caption)}</figcaption></figure>'
        for name, caption in pictures if failure[name])
    if failure["checks"]:
        lines = "".join(
            f"<li>{_chip(check['status'])} <b>{name.capitalize()}</b>"
            f"{': ' + _text('; '.join(check['reasons'])) if check['reasons'] else ''}</li>"
            for name, check in failure["checks"].items() if check["status"] != "n/a")
    else:
        lines = f"<li>{_chip(FAIL)} <b>No picture returned</b>: {_text(failure['note'])}</li>"
    return (f'<article class="card"><h3>Failure {number} of {total}: {_text(failure["product_id"])}</h3>'
            f'<p class="muted">{_text(failure["version"])}</p><p>Request: {_text(failure["request"])}</p>'
            f'<div class="pictures">{figures}</div><ul class="checks">{lines}</ul></article>')


def _harder_rows(rows: list[dict]) -> str:
    body = ""
    for row in rows:
        colour = "red" if row["label"] in (REAL_DROP, CONTROL_WARNING) else ""
        change = "—" if row["drop"] is None else f"{-row['drop'] * 100:+.0f} points".replace("+0 ", "0 ").replace("-0 ", "0 ")
        body += (f"<tr><th scope=\"row\">{_text(row['name'])}<small>strength {_text(row['strength'])}</small></th>"
                 f"<td class=\"num\">{row['n_pairs']}</td><td class=\"num\">{percent(row['acc_original'])}</td>"
                 f"<td class=\"num\">{percent(row['acc_twisted'])}</td><td class=\"num\">{change}</td>"
                 f"<td class=\"verdict\"><span class=\"chip {colour}\">{_text(row['label'])}</span>"
                 f"<small>{_text(row['reason'])}</small></td></tr>")
    return body


def _agreement_html(report: dict) -> str:
    if not report["agreement"]:
        return ("<p>No human ratings yet, so nobody has confirmed that these checks are right. "
                "Open review.html, rate the pictures, put the downloaded file in this folder and "
                "build the report again.</p>")
    body = ""
    for name, row in report["agreement"].items():
        note = "" if not row["n"] else "indicative only" if row["indicative_only"] else "good enough to use"
        body += (f"<tr><th scope=\"row\">{name.capitalize()}</th><td class=\"num\">{row['n']}</td>"
                 f"<td class=\"num\">{percent(row['rate'])}</td><td class=\"num\">{row['people_failed_them']} "
                 f"of {row['we_passed']}</td><td>{note or 'not rated'}</td></tr>")
    return (f"<p>{report['raters']} person(s) rated pictures without seeing these verdicts. Below "
            f"{MIN_AGREEMENT:.0%} agreement a check is indicative only.</p><div class=\"scroll\"><table><thead><tr>"
            "<th>Check</th><th class=\"num\">Ratings</th><th class=\"num\">Agreed</th>"
            "<th class=\"num\">We passed, a person failed</th><th>Use</th></tr></thead>"
            f"<tbody>{body}</tbody></table></div>")


def _claims_html(report: dict) -> str:
    if not report["claims"]:
        return "<p>No claimed scores were given.</p>"
    body = "".join(
        f"<tr><th scope=\"row\">{_text(c['metric'])}<small>{_text(c.get('source'))}</small></th>"
        f"<td class=\"num\">{percent(c['value'])}</td><td class=\"num\">{percent(c['measured'])}</td><td>"
        + (_text(f"{c['difference'] * 100:+.0f} points under our tests") if c["difference"] is not None
           else "not comparable: this run does not measure it") + "</td></tr>" for c in report["claims"])
    return ("<div class=\"scroll\"><table><thead><tr><th>Score</th><th class=\"num\">Claimed</th>"
            f"<th class=\"num\">Measured here</th><th>Difference</th></tr></thead><tbody>{body}</tbody></table></div>")


def render(report: dict, run_dir: Path) -> str:
    title = f"Product photo test: {report['model']}"
    checks = "".join(
        _figure(percent(row["rate"]), name.capitalize(),
                f"{WHAT[name]}; {row['passed']} of {row['n']}"
                + (f", {row['review']} undecided" if row["review"] else ""))
        for name, row in report["checks"].items())
    cost, speed = report["cost"], report["speed"]
    banner = ('<p class="banner red">SAMPLE DATA, NOT A REAL RESULT: drawn products, not photos.</p>'
              if report["is_sample"] else "")
    if any(row["label"] == CONTROL_WARNING for row in report["controls"]):
        banner += ('<p class="banner amber">Re-saving the photo alone changed the score. Check the setup '
                   "before trusting the other results.</p>")
    total = report["counts"]["failed"]
    failures = "".join(_failure(n, total, f, run_dir) for n, f in enumerate(report["failures"], start=1))
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_text(title)}</title><style>{CSS}{EXTRA_CSS}</style></head><body>
{banner}
<section id="headline"><h1>{_text(title)}</h1><p class="lead">{_text(headline(report))}</p>
<div class="figures">{checks}</div></section>
<section><h2>Speed and cost</h2><div class="figures">
{_figure(_seconds(speed["median"]), "Typical time per picture", f"slowest 5% took {_seconds(speed['p95'])} or more")}
{_figure(money(cost["price_per_image"]), "Cost per picture", f"{cost['pictures']} pictures, {money(cost['total'])} in total")}
{_figure(money(cost["per_usable"]), "Cost per usable picture", "price divided by the usable share")}
</div></section>
<section><h2>Harder versions</h2><p>The same requests with worse photos or typos, compared with the clean
version of the same request. The control should not change anything.</p>
<div class="scroll"><table><thead><tr><th>Version</th><th class="num">Pairs</th><th class="num">Clean</th>
<th class="num">Harder</th><th class="num">Change</th><th>Verdict</th></tr></thead>
<tbody>{_harder_rows(report["harder"] + report["controls"])}</tbody></table></div></section>
<section><h2>Failed examples</h2>{failures or "<p>No output failed.</p>"}
{f'<p class="muted">Showing {len(report["failures"])} of {total} failures.</p>' if total > len(report["failures"]) else ""}</section>
<section><h2>Can these checks be trusted?</h2>{_agreement_html(report)}</section>
<section><h2>Claimed and measured</h2>{_claims_html(report)}</section>
<section><h2>Limitations</h2><ul>{"".join(f"<li>{_text(note)}</li>" for note in _limits(report))}</ul></section>
<section><h2>Run details</h2><dl><dt>Run</dt><dd>{_text(report["run_id"])}</dd>
<dt>Judge</dt><dd>{_text(report["judge_model"])}</dd><dt>Test pack</dt><dd>{_text(report["pack_sha256"][:12])}</dd>
<dt>Outputs</dt><dd>{report["counts"]["outputs"]}, of which {report["counts"]["no_picture"]} without a picture
(counted as failed)</dd></dl></section>
</body></html>
"""


def write_report(run_dir: Path, examples: int = 12) -> dict:
    report = build_report(run_dir, examples)
    page = render(report, run_dir)
    (run_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    (run_dir / "report.html").write_text(page, encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=12)
    args = parser.parse_args(argv)
    try:
        report = write_report(args.run_dir, args.examples)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"{headline(report)}\nwrote {args.run_dir / 'report.html'}")


if __name__ == "__main__":
    main()

"""One page comparing several models that took the same test.

    python -m twisttest.image.compare runs/image/a runs/image/b --out runs/image/compare.html
"""

from __future__ import annotations

import argparse
from pathlib import Path

from twisttest.analysis.io import read_json
from twisttest.image.report import NAMES, money, percent
from twisttest.report.html import CSS, _text

SETTINGS = {
    "pack_sha256": "test pack", "max_side": "photo size (--max-side)", "seed": "seed", "twists": "harder versions",
    "clean_runs": "number of clean runs", "judge_model": "judge", "limits": "check limits",
}


def load(folders: list[Path]) -> list[dict]:
    """The reports, or a ValueError if they did not take the same test."""
    reports = [read_json(folder / "report.json") for folder in folders]
    if len(reports) < 2:
        raise ValueError("give at least two run folders")
    first = reports[0]
    for report in reports[1:]:
        different = [name for key, name in SETTINGS.items()
                     if report["comparable_settings"][key] != first["comparable_settings"][key]]
        if different:
            raise ValueError(f"{report['run_id']} and {first['run_id']} cannot be compared: "
                             f"different {', '.join(different)}")
    return reports


def render(reports: list[dict]) -> str:
    versions = [(row["twist"], row["strength"]) for row in reports[0]["harder"]]
    heads = ["Usable", "Preservation", "Accuracy", "Instruction", "Quality",
             *(NAMES.get(twist, twist) for twist, _ in versions), "Typical time", "Cost per picture",
             "Cost per usable picture"]
    body = ""
    for report in sorted(reports, key=lambda r: -(r["usable"]["rate"] or 0)):
        usable = report["usable"]
        ci = f"<small>{percent(usable['ci'][0])} to {percent(usable['ci'][1])}</small>" if usable["ci"] else ""
        harder = {(row["twist"], row["strength"]): row["acc_twisted"] for row in report["harder"]}
        speed = report["speed"]["median"]
        cells = [percent(usable["rate"]) + ci, *(percent(c["rate"]) for c in report["checks"].values()),
                 *(percent(harder.get(version)) for version in versions),
                 "—" if speed is None else f"{speed:.1f} s", money(report["cost"]["price_per_image"]),
                 money(report["cost"]["per_usable"])]
        body += (f"<tr><th scope=\"row\">{_text(report['model'])}</th>"
                 + "".join(f"<td class=\"num\">{cell}</td>" for cell in cells) + "</tr>")
    first = reports[0]
    sample = ('<p class="banner red">SAMPLE DATA, NOT A REAL RESULT.</p>'
              if any(r["is_sample"] for r in reports) else "")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Product photo test: comparison</title><style>{CSS}</style></head><body>{sample}
<h1>Product photo test: {len(reports)} models compared</h1>
<p>Same {first["n_items"]} requests on {first["n_products"]} products, same harder versions, same judge
({_text(first["judge_model"])}).</p>
<div class="scroll"><table class="wide"><thead><tr><th>Model</th>{"".join(f'<th class="num">{_text(h)}</th>' for h in heads)}</tr></thead>
<tbody>{body}</tbody></table></div>
<p>Under each usable rate is its likely range. When two ranges overlap a lot, this test cannot say which
model is better. The five rates before the harder versions use clean photos and requests.</p></body></html>
"""


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run folders holding report.json")
    parser.add_argument("--out", type=Path, default=Path("runs/image/compare.html"))
    args = parser.parse_args(argv)
    try:
        page = render(load(args.runs))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

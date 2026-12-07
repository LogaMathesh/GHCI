"""Quick look at Module 1's records: original against twisted, per twist.

Counts only, for testing the pipeline. Module 4 builds the real report with
intervals and significance tests.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_RECORDS = Path(__file__).resolve().parents[1] / "runs" / "trial.jsonl"


def summarize(records: list[dict[str, Any]]) -> tuple[Counter, dict[str, Counter], list[dict]]:
    """Return (original totals, totals per twist, right-to-wrong records)."""
    originals = {(r["item_id"], r["run"]): r for r in records if r["kind"] == "original"}
    overall = Counter(
        "unreadable" if r["correct"] is None else "right" if r["correct"] else "wrong"
        for r in originals.values()
    )
    twists: dict[str, Counter] = {}
    flips = []
    for record in records:
        if record["kind"] != "twisted":
            continue
        # id is <item_id>__<twist>__<strength>__<seed>
        _, name, strength, _ = record["id"].rsplit("__", 3)
        counts = twists.setdefault(f"{name} {strength}", Counter())
        original = originals.get((record["item_id"], record["run"]))
        if original is None:
            counts["no_original"] += 1
        elif original["correct"] is None or record["correct"] is None:
            counts["excluded"] += 1
        else:
            counts["pairs"] += 1
            counts["original_right"] += original["correct"]
            counts["twisted_right"] += record["correct"]
            if original["correct"] and not record["correct"]:
                counts["right_to_wrong"] += 1
                flips.append(record)
            elif record["correct"] and not original["correct"]:
                counts["wrong_to_right"] += 1
    return overall, twists, flips


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    args = parser.parse_args(argv)
    if not args.records.is_file():
        parser.error(f"{args.records} not found; run twisttest.runner.run first")
    with args.records.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    overall, twists, flips = summarize(records)
    print(f"Original questions: {overall['right']} right, {overall['wrong']} wrong, "
          f"{overall['unreadable']} unreadable\n")
    print(f"{'twist':<26}{'pairs':>6}{'orig':>6}{'twisted':>8}{'right>wrong':>12}"
          f"{'wrong>right':>12}{'excluded':>9}")
    for name, c in sorted(twists.items()):
        print(f"{name:<26}{c['pairs']:>6}{c['original_right']:>6}{c['twisted_right']:>8}"
              f"{c['right_to_wrong']:>12}{c['wrong_to_right']:>12}"
              f"{c['excluded'] + c['no_original']:>9}")
    if flips:
        print("\nRight on the original, wrong on the twist:")
        for r in flips:
            print(f"  {r['id']} (run {r['run']}): expected {r['answer']}, got {r['extracted']}")
    print("\nPreview only. Results on variants Module 3 has not checked are not reportable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

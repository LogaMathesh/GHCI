"""Hand-check: a person judges a seeded sample of variants.

    python -m twisttest.checks.handcheck --validated data/validated.jsonl --items data/items.jsonl
        [--out runs/handcheck.jsonl] [--n 30] [--seed 42] [--status passed]

Samples ``--n`` variants (seeded, spread across twists), shows the original
question, the variant and the expected answer, and asks ``ok``, ``flawed`` or
``skip`` (``q`` stops early). Each answer is appended to ``--out`` as
{"variant_id", "verdict", "note"}. Variants already in that file are not asked
again. At the end it prints the flaw rate, overall and per twist:
flawed / (ok + flawed); skipped rows are not counted.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from twisttest.checks.schema import read_jsonl

DEFAULT_OUT = Path("runs/handcheck.jsonl")
VERDICTS = ("ok", "flawed", "skip")


def sample_for_handcheck(
    rows: Iterable[dict[str, Any]], n: int = 30, seed: int = 42
) -> list[dict[str, Any]]:
    """Up to ``n`` rows, seeded, taken round-robin across twists (sorted by name)."""
    by_twist: dict[str, list[dict[str, Any]]] = {}
    seen: set[str] = set()
    for row in rows:
        variant_id = str(row.get("variant_id", ""))
        if not variant_id or variant_id in seen:
            continue
        seen.add(variant_id)
        by_twist.setdefault(str(row.get("twist", "unknown")), []).append(row)
    queues = []
    for twist in sorted(by_twist):
        bucket = sorted(by_twist[twist], key=lambda r: str(r["variant_id"]))
        random.Random(f"{seed}|{twist}").shuffle(bucket)
        queues.append(bucket)
    sample: list[dict[str, Any]] = []
    while len(sample) < n and any(queues):
        for queue in queues:
            if queue and len(sample) < n:
                sample.append(queue.pop(0))
    return sample


def read_verdicts(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path) if Path(path).exists() else []


def append_verdict(path: Path, variant_id: str, verdict: str, note: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {"variant_id": variant_id, "verdict": verdict, "note": note}
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(line, ensure_ascii=False) + "\n")


def flaw_rates(verdicts: list[dict[str, Any]], twist_of: dict[str, str]) -> dict[str, Any]:
    """Flaw rate overall and per twist. The last verdict for a variant counts."""
    latest = {row["variant_id"]: row["verdict"] for row in verdicts if "variant_id" in row}

    def rate(values: list[str]) -> dict[str, Any]:
        ok, flawed = values.count("ok"), values.count("flawed")
        return {
            "ok": ok,
            "flawed": flawed,
            "skip": values.count("skip"),
            "flaw_rate": flawed / (ok + flawed) if ok + flawed else None,
        }

    per_twist: dict[str, list[str]] = {}
    for variant_id, verdict in latest.items():
        per_twist.setdefault(twist_of.get(variant_id, "unknown"), []).append(verdict)
    return {
        "overall": rate(list(latest.values())),
        "per_twist": {twist: rate(per_twist[twist]) for twist in sorted(per_twist)},
    }


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def format_rates(rates: dict[str, Any]) -> str:
    def line(name: str, r: dict[str, Any]) -> str:
        return f"{name:<20} flaw rate {_percent(r['flaw_rate']):>6}  (flawed {r['flawed']}, ok {r['ok']}, skipped {r['skip']})"

    lines = [line("overall", rates["overall"])]
    lines += [line(twist, r) for twist, r in rates["per_twist"].items()]
    return "\n".join(lines)


def run_handcheck(
    validated: list[dict[str, Any]],
    items: dict[str, dict[str, Any]],
    out: Path,
    *,
    n: int = 30,
    seed: int = 42,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Ask about each sampled variant not yet in ``out``; return the flaw rates."""
    done = {row.get("variant_id") for row in read_verdicts(out)}
    sample = sample_for_handcheck(validated, n=n, seed=seed)
    todo = [row for row in sample if row["variant_id"] not in done]
    print_fn(f"{len(sample)} variants sampled, {len(sample) - len(todo)} already checked, {len(todo)} to go.")
    for index, row in enumerate(todo, start=1):
        original = items.get(row["item_id"], {})
        print_fn(
            f"\n[{index}/{len(todo)}] {row['variant_id']}  (twist {row.get('twist')}, "
            f"status {row.get('validator_status')})\n"
            f"ORIGINAL: {original.get('question', '(original not found)')}\n"
            f"VARIANT : {row.get('question')}\n"
            f"EXPECTED ANSWER: {row.get('answer')}"
        )
        verdict = ""
        while verdict not in VERDICTS:
            verdict = input_fn("ok / flawed / skip (q to stop): ").strip().lower()
            if verdict == "q":
                break
        if verdict == "q":
            break
        note = input_fn("note (optional): ").strip()
        append_verdict(out, row["variant_id"], verdict, note)

    twist_of = {str(row["variant_id"]): str(row.get("twist", "unknown")) for row in validated}
    rates = flaw_rates(read_verdicts(out), twist_of)
    print_fn("\n" + format_rates(rates))
    return rates


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hand-check a seeded sample of variants.")
    parser.add_argument("--validated", type=Path, required=True)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--status", choices=("passed", "flagged", "rejected", "unverified"),
                        help="sample only variants with this validator_status (default: all)")
    args = parser.parse_args(argv)
    validated = read_jsonl(args.validated)
    if args.status:
        validated = [row for row in validated if row.get("validator_status") == args.status]
    items = {row["item_id"]: row for row in read_jsonl(args.items)}
    run_handcheck(validated, items, args.out, n=args.n, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

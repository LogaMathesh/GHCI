"""Run GSM8K items and validated variants against an OpenAI-compatible model.

    python -m twisttest.runner.run --items data/items.jsonl [--variants data/validated.jsonl]
        --address http://127.0.0.1:8080/v1 --model NAME --runs 3 --out runs/records.jsonl

Writes one records.jsonl line per question asked, in the shared contract format.
Resumable: a record_id that is already in --out is not asked again.
"""
import argparse
import json
import os
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from twisttest.runner.adapter import ask
from twisttest.runner.cache import ReplyCache
from twisttest.scoring.extract import extract, is_correct

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "runs" / "records.jsonl"
DEFAULT_CACHE = ROOT / "runs" / "cache"
DEFAULT_PROMPT = ROOT / "twisttest" / "prompts" / "gsm8k_v2.txt"
# The prompt for each --answer-mode when --prompt is not given.
PROMPTS = {"numeric": DEFAULT_PROMPT, "exact": ROOT / "twisttest" / "prompts" / "short_answer_v1.txt"}

ITEM_FIELDS = ("item_id", "question", "answer")
VARIANT_FIELDS = ("variant_id", "item_id", "question", "answer", "validator_status")
PASSED = "passed"


def iter_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield (line number, object) for every non-blank line."""
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            yield line_number, record


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [record for _, record in iter_jsonl(path)]


def _require(row: dict[str, Any], fields: tuple[str, ...], path: Path, line: int) -> None:
    missing = [field for field in fields if field not in row]
    if missing:
        raise ValueError(f"{path}:{line}: missing required field(s): {', '.join(missing)}")
    for field in fields:
        if not isinstance(row[field], str) or not row[field]:
            raise ValueError(f"{path}:{line}: field {field!r} must be a non-empty string")


def record_id(target_id: str, run: int) -> str:
    """Deterministic id of one question asked once: '<variant_id or item_id>__run<run>'."""
    return f"{target_id}__run{run}"


def load_items(path: Path) -> list[dict[str, Any]]:
    items = []
    seen: set[str] = set()
    for line, row in iter_jsonl(path):
        _require(row, ITEM_FIELDS, path, line)
        if row["item_id"] in seen:
            raise ValueError(f"{path}:{line}: duplicate item_id {row['item_id']!r}")
        seen.add(row["item_id"])
        items.append(row)
    return items


def load_variants(path: Path) -> tuple[list[dict[str, Any]], Counter]:
    """Return (passed variants, count of skipped rows per validator_status)."""
    passed = []
    skipped: Counter = Counter()
    for line, row in iter_jsonl(path):
        _require(row, VARIANT_FIELDS, path, line)
        if row["validator_status"] == PASSED:
            passed.append({**row, "_line": line})
        else:
            skipped[row["validator_status"]] += 1
    return passed, skipped


def build_targets(
    items: list[dict[str, Any]],
    variants: list[dict[str, Any]],
    variants_path: Path | None = None,
) -> list[dict[str, Any]]:
    """One target per original item and per passed variant."""
    targets = []
    item_ids = set()
    seen_target_ids: set[str] = set()

    for item in items:
        item_ids.add(item["item_id"])
        targets.append({
            "target_id": item["item_id"],
            "item_id": item["item_id"],
            "variant_id": None,
            "kind": "original",
            "question": item["question"],
            "answer": item["answer"],
        })
        seen_target_ids.add(item["item_id"])

    for variant in variants:
        where = f"{variants_path}:{variant.get('_line', '?')}"
        variant_id = variant["variant_id"]
        if variant_id in seen_target_ids:
            raise ValueError(f"{where}: duplicate variant_id {variant_id!r}")
        if variant["item_id"] not in item_ids:
            raise ValueError(
                f"{where}: variant {variant_id!r} references item_id {variant['item_id']!r}, "
                "which is not in the items file"
            )
        targets.append({
            "target_id": variant_id,
            "item_id": variant["item_id"],
            "variant_id": variant_id,
            "kind": "twisted",
            "question": variant["question"],
            "answer": variant["answer"],
        })
        seen_target_ids.add(variant_id)

    return targets


def read_existing(path: Path) -> dict[str, dict[str, Any]]:
    """Records already in the output file, by record_id. Duplicates are an error."""
    existing: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return existing
    for line, record in iter_jsonl(path):
        rid = record.get("record_id")
        if not isinstance(rid, str) or not rid:
            raise ValueError(f"{path}:{line}: existing record has no record_id")
        if rid in existing:
            raise ValueError(
                f"{path}:{line}: duplicate record_id {rid!r} in existing output; "
                "fix or remove the file before resuming"
            )
        existing[rid] = record
    return existing


def make_record(
    target: dict[str, Any],
    run: int,
    model: str,
    temperature: float,
    reply: str,
    answer_mode: str = "numeric",
) -> dict[str, Any]:
    if answer_mode == "numeric":
        extracted = extract(reply)
        correct = is_correct(extracted, target["answer"])
    elif answer_mode == "exact":
        matches = re.findall(r"(?im)^\s*(?:answer|label)\s*:\s*(.+?)\s*$", reply)
        extracted = (matches[-1] if matches else reply).strip().rstrip(".") or None
        normalize = lambda value: " ".join(value.casefold().split()).strip().rstrip(".")
        correct = (
            None if extracted is None else normalize(extracted) == normalize(target["answer"])
        )
    else:
        raise ValueError(f"Unknown answer mode: {answer_mode}")
    failure_type = None if correct is True else "wrong_answer" if correct is False else "unreadable"
    return {
        "record_id": record_id(target["target_id"], run),
        "item_id": target["item_id"],
        "variant_id": target["variant_id"],
        "kind": target["kind"],
        "model": model,
        "run": run,
        "model_output": reply,
        "extracted_answer": extracted,
        "correct": correct,
        "failure_type": failure_type,
        "temperature": temperature,
    }


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    def part(kind: str) -> dict[str, Any]:
        rows = [r for r in records if r.get("kind") == kind]
        correct = sum(r.get("correct") is True for r in rows)
        wrong = sum(r.get("correct") is False for r in rows)
        readable = correct + wrong
        return {
            "records": len(rows),
            "correct": correct,
            "wrong": wrong,
            "unreadable": len(rows) - readable,
            "accuracy": correct / readable if readable else None,
        }

    return {"original": part("original"), "twisted": part("twisted")}


def _percent(value: float | None) -> str:
    return "n/a (no readable answers)" if value is None else f"{value * 100:.1f}%"


def format_summary(summary: dict[str, Any], n_twisted_questions: int, skipped: Counter) -> str:
    original, twisted = summary["original"], summary["twisted"]
    lines = [
        f"Original score: {_percent(original['accuracy'])} "
        f"({original['correct']} of {original['correct'] + original['wrong']} readable answers correct)",
        f"Unreadable answers: {original['unreadable'] + twisted['unreadable']} "
        f"(original {original['unreadable']}, twisted {twisted['unreadable']})",
        f"Twisted questions run: {n_twisted_questions} ({twisted['records']} records), "
        f"twisted score: {_percent(twisted['accuracy'])}",
    ]
    if skipped:
        detail = ", ".join(f"{status}: {count}" for status, count in sorted(skipped.items()))
        lines.append(f"Variants skipped (validator_status not passed): {sum(skipped.values())} ({detail})")
    return "\n".join(lines)


def main(argv: list[str] | None = None, ask_fn=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--variants", type=Path, help="validated.jsonl; only validator_status passed is run")
    parser.add_argument("--address", required=True, help="OpenAI-compatible API base URL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--key", default=os.environ.get("OPENAI_API_KEY", "local"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--answer-mode",
        choices=("numeric", "exact"),
        default="numeric",
        help="numeric extraction for GSM8K, or normalized exact text matching",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--prompt", type=Path, help="default: gsm8k_v2.txt, or short_answer_v1.txt for exact")
    args = parser.parse_args(argv)
    args.prompt = args.prompt or PROMPTS[args.answer_mode]
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    ask_fn = ask if ask_fn is None else ask_fn

    items = load_items(args.items)
    variants, skipped = load_variants(args.variants) if args.variants else ([], Counter())
    if args.variants:
        print(
            f"Variants: {len(variants)} passed will be run, "
            f"{sum(skipped.values())} skipped (validator_status not passed)",
            flush=True,
        )
    targets = build_targets(items, variants, args.variants)
    prompt_template = args.prompt.read_text(encoding="utf-8")
    cache = ReplyCache(args.cache_dir)
    total = len(targets) * args.runs
    existing = read_existing(args.out)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    processed = 0
    with args.out.open("a", encoding="utf-8", newline="\n") as output:
        for target in targets:
            prompt = prompt_template.replace("{question}", target["question"])
            for run in range(1, args.runs + 1):
                processed += 1
                rid = record_id(target["target_id"], run)
                if rid in existing:
                    print(f"{processed}/{total}: skipped {rid} (already in output)", flush=True)
                    continue

                reply = cache.get_or_call(
                    args.model,
                    prompt,
                    args.temperature,
                    run,
                    lambda: ask_fn(args.address, args.model, prompt, args.key, args.temperature),
                )
                record = make_record(
                    target, run, args.model, args.temperature, reply, args.answer_mode
                )
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
                existing[rid] = record
                result = record["failure_type"] or "correct"
                print(f"{processed}/{total}: {rid} {result}", flush=True)

    selected = [
        existing[record_id(target["target_id"], run)]
        for target in targets
        for run in range(1, args.runs + 1)
        if record_id(target["target_id"], run) in existing
    ]
    n_twisted = sum(target["kind"] == "twisted" for target in targets)
    print(format_summary(summarize_records(selected), n_twisted, skipped), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

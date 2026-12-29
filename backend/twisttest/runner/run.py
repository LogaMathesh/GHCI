"""Run GSM8K items and validated variants against an OpenAI-compatible model."""
import argparse
import json
import os
from pathlib import Path
from typing import Any

from twisttest.runner.adapter import ask
from twisttest.runner.cache import ReplyCache
from twisttest.scoring.extract import extract, is_correct

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "runs" / "records.jsonl"
DEFAULT_CACHE = ROOT / "runs" / "cache"
DEFAULT_PROMPT = ROOT / "twisttest" / "prompts" / "gsm8k_v1.txt"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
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
            records.append(record)
    return records


def build_targets(
    items: list[dict[str, Any]],
    variants: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    targets = []
    item_by_id = {}
    seen_target_ids = set()

    for item in items:
        item_id = item.get("id")
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("Each item must have a non-empty string id")
        if item_id in item_by_id:
            raise ValueError(f"Duplicate item id: {item_id}")
        item_by_id[item_id] = item
        targets.append({
            "id": item_id,
            "item_id": item_id,
            "kind": "original",
            "question": item["question"],
            "answer": item["answer"],
        })
        seen_target_ids.add(item_id)

    for variant in variants:
        if variant.get("status") != "passed":
            continue
        variant_id = variant.get("id")
        item_id = variant.get("item_id")
        question = variant.get("question")
        if not isinstance(variant_id, str) or not variant_id:
            raise ValueError("Each passed variant must have a non-empty string id")
        if variant_id in seen_target_ids:
            raise ValueError(f"Duplicate target id: {variant_id}")
        if item_id not in item_by_id:
            raise ValueError(f"Variant {variant_id} references unknown item: {item_id}")
        if not isinstance(question, str) or not question:
            raise ValueError(f"Passed variant {variant_id} must have a question")
        targets.append({
            "id": variant_id,
            "item_id": item_id,
            "kind": "twisted",
            "question": question,
            "answer": variant.get("answer", item_by_id[item_id]["answer"]),
        })
        seen_target_ids.add(variant_id)

    return targets


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    correct = sum(record["correct"] is True for record in records)
    wrong = sum(record["correct"] is False for record in records)
    unreadable = sum(record["correct"] is None for record in records)
    scored = correct + wrong
    return {
        "records": len(records),
        "correct": correct,
        "wrong": wrong,
        "unreadable_count": unreadable,
        "score": f"{correct}/{scored}",
        "accuracy": correct / scored if scored else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--variants", type=Path)
    parser.add_argument("--address", required=True, help="OpenAI-compatible API base URL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--key", default=os.environ.get("OPENAI_API_KEY", "local"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    items = read_jsonl(args.items)
    variants = read_jsonl(args.variants) if args.variants else []
    targets = build_targets(items, variants)
    prompt_template = args.prompt.read_text(encoding="utf-8")
    cache = ReplyCache(args.cache_dir)
    total = len(targets) * args.runs
    records_by_key: dict[tuple[str, int], dict[str, Any]] = {}

    if args.out.exists():
        for record in read_jsonl(args.out):
            record_id = record.get("id")
            run_number = record.get("run")
            if not isinstance(record_id, str) or not isinstance(run_number, int):
                raise ValueError(f"Existing output record lacks a valid id or run: {args.out}")
            key = (record_id, run_number)
            if key in records_by_key:
                raise ValueError(f"Duplicate existing output record: {record_id}, run {run_number}")
            records_by_key[key] = record

    args.out.parent.mkdir(parents=True, exist_ok=True)
    processed = 0
    with args.out.open("a", encoding="utf-8", newline="\n") as output:
        for target in targets:
            prompt = prompt_template.replace("{question}", target["question"])
            for run_number in range(1, args.runs + 1):
                processed += 1
                key = (target["id"], run_number)
                if key in records_by_key:
                    print(f"{processed}/{total}: skipped {target['id']} run {run_number}", flush=True)
                    continue

                reply = cache.get_or_call(
                    args.model,
                    prompt,
                    args.temperature,
                    run_number,
                    lambda: ask(
                        args.address,
                        args.model,
                        prompt,
                        args.key,
                        args.temperature,
                    ),
                )
                prediction = extract(reply)
                record = {
                    "id": target["id"],
                    "item_id": target["item_id"],
                    "kind": target["kind"],
                    "run": run_number,
                    "model": args.model,
                    "temperature": args.temperature,
                    "question": target["question"],
                    "answer": target["answer"],
                    "response": reply,
                    "extracted": prediction,
                    "correct": is_correct(prediction, target["answer"]),
                }
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
                records_by_key[key] = record
                result = (
                    "unreadable" if record["correct"] is None
                    else "correct" if record["correct"] else "wrong"
                )
                print(f"{processed}/{total}: {target['id']} run {run_number} {result}", flush=True)

    selected_records = [
        records_by_key[(target["id"], run_number)]
        for target in targets
        for run_number in range(1, args.runs + 1)
        if (target["id"], run_number) in records_by_key
    ]
    print(json.dumps(summarize_records(selected_records), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Convert between Module 1's current field names and the shared contract.

Temporary glue: delete it once Module 1 reads and writes the contract names.

  items     Module 1 items.jsonl (`id`)  ->  contract items (`item_id`, `benchmark`)
  variants  contract validated.jsonl     ->  what Module 1's runner reads (`id`, `status`)

Neither command overwrites its input; Module 1's files are only read.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

DATA = Path(__file__).resolve().parents[1] / "data"
UNCHECKED_NOTE = "NOT CHECKED: Module 3 was not run"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def contract_items(rows: list[dict[str, Any]], benchmark: str = "gsm8k") -> list[dict[str, str]]:
    return [
        {
            "item_id": row["id"],
            "benchmark": benchmark,
            "question": row["question"],
            "answer": row["answer"],
        }
        for row in rows
    ]


def runner_variants(rows: list[dict[str, Any]],
                    allow_unchecked: bool = False) -> list[dict[str, Any]]:
    """Add the `id` and `status` fields Module 1's runner looks for.

    A row without `validator_status` has not been through Module 3, and is
    refused unless `allow_unchecked` is set. Even then only rule-based ("safe")
    variants are let through: LLM output is never scored unverified.
    """
    converted = []
    for row in rows:
        variant_id = row["variant_id"]
        status = row.get("validator_status")
        notes = row.get("validator_notes", "")
        if status is None:
            if not allow_unchecked:
                raise ValueError(
                    f"{variant_id} has no validator_status. Run Module 3 first, "
                    "or pass --allow-unchecked for a trial run."
                )
            if row.get("family") != "safe":
                raise ValueError(f"{variant_id}: only safe-family variants may skip Module 3")
            status, notes = "passed", UNCHECKED_NOTE
        converted.append({**row, "id": variant_id, "status": status, "validator_notes": notes})
    return converted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    items = commands.add_parser("items", help="Module 1 items to contract items")
    items.add_argument("--in", dest="source", type=Path, default=DATA / "items.jsonl")
    items.add_argument("--out", type=Path, default=DATA / "items.contract.jsonl")
    variants = commands.add_parser("variants", help="contract variants to runner input")
    variants.add_argument("--in", dest="source", type=Path, default=DATA / "validated.jsonl")
    variants.add_argument("--out", type=Path, default=DATA / "validated.module1.jsonl")
    variants.add_argument("--allow-unchecked", action="store_true",
                          help="trial run without Module 3; results are not reportable")
    args = parser.parse_args(argv)
    if args.source.resolve() == args.out.resolve():
        parser.error("--out must differ from --in")
    try:
        rows = read_jsonl(args.source)
        if args.command == "items":
            converted = contract_items(rows)
        else:
            converted = runner_variants(rows, args.allow_unchecked)
    except KeyError as error:
        parser.error(f"{args.source}: a line is missing the field {error}")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    write_jsonl(args.out, converted)
    print(f"Wrote {len(converted)} lines to {args.out}")
    if args.command == "variants":
        print("Status counts:", dict(Counter(row["status"] for row in converted)))
        unchecked = sum(row["validator_notes"] == UNCHECKED_NOTE for row in converted)
        if unchecked:
            print(f"WARNING: {unchecked} variants were NOT checked by Module 3. "
                  "Use these results to test the pipeline only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

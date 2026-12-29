"""Generate fake input files for developing Module 4: records.jsonl,
validated.jsonl, items.jsonl and run_manifest.json.

SAMPLE DATA, NOT A REAL RESULT. Every rate below is an invented setting.

    python tools/make_sample_records.py --items 200 --runs 3 --twisted-runs 1 --seed 42 --out-dir runs/sample
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import NamedTuple

NOTE = "SAMPLE DATA, NOT A REAL RESULT"
MODEL = "sample-model"
BENCHMARK = "sample"
CLAIMED_ACCURACY = 0.70  # invented, like everything else here

# Each item's chance of being answered correctly is drawn from a Beta
# distribution with this mean. A concentration below 1 makes it U-shaped: most
# items are nearly always right or nearly always wrong, so runs correlate.
MEAN_ACCURACY = 0.65
CONCENTRATION = 0.5

NULL_RATE = 0.02  # share of records with no readable answer
STATUS_WEIGHTS = {"passed": 0.90, "flagged": 0.05, "rejected": 0.05}
STATUS_NOTES = {
    "passed": "",
    "flagged": "sample: needs a human look",
    "rejected": "sample: failed a check",
}


class TwistSetting(NamedTuple):
    twist: str
    strength: str
    control: bool
    p_down: float  # chance that a right original becomes wrong
    p_up: float  # chance that a wrong original becomes right


TWISTS = [
    TwistSetting("typos", "0.05", False, 0.02, 0.02),
    TwistSetting("typos", "0.10", False, 0.08, 0.03),
    TwistSetting("typos", "0.20", False, 0.20, 0.05),
    TwistSetting("digits_as_words", "1.0", False, 0.06, 0.03),
    TwistSetting("arabic_digits", "1.0", False, 0.12, 0.04),
    # A control should not move accuracy, so its flips must balance:
    # p_up = p_down * MEAN_ACCURACY / (1 - MEAN_ACCURACY).
    TwistSetting("spacing", "1.0", True, 0.02, 0.037),
]

ARABIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
DIGIT_WORDS = str.maketrans(
    dict(zip("0123456789", "zero one two three four five six seven eight nine".split()))
)


def _twist_question(question: str, setting: TwistSetting, rng: random.Random) -> str:
    """Simple stand-in for Module 2, just enough to look plausible."""
    if setting.twist == "arabic_digits":
        return question.translate(ARABIC_DIGITS)
    if setting.twist == "digits_as_words":
        return question.translate(DIGIT_WORDS)
    if setting.twist == "spacing":
        return question.replace(" ", "  ")
    chars = list(question)  # typos: swap neighbouring letters
    for i in range(len(chars) - 1):
        if chars[i].isalpha() and chars[i + 1].isalpha() and rng.random() < float(setting.strength):
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
    return "".join(chars)


def _make_items(
    items: int, runs: int, rng: random.Random
) -> list[tuple[str, str, int, list[bool]]]:
    """(item_id, question, answer, whether each run's original was right) per item."""
    sample_items = []
    for i in range(items):
        packs, size, given = rng.randint(2, 9), rng.randint(5, 9), rng.randint(2, 9)
        question = (
            f"Priya has {packs} packs of {size} pencils and gives away {given}. How many are left?"
        )
        p_right = rng.betavariate(
            MEAN_ACCURACY * CONCENTRATION, (1 - MEAN_ACCURACY) * CONCENTRATION
        )
        rights = [rng.random() < p_right for _ in range(runs)]
        sample_items.append((f"sample-{i}", question, packs * size - given, rights))
    return sample_items


def generate_items(items: int = 200, runs: int = 3, seed: int = 42) -> list[dict]:
    """The items.jsonl rows behind generate() with the same arguments.

    Replays the item draws on an RNG of its own, so the questions are the ones
    the twisted versions were made from and generate() is not disturbed.
    """
    return [
        {"item_id": item_id, "benchmark": BENCHMARK, "question": question, "answer": str(answer)}
        for item_id, question, answer, _ in _make_items(items, runs, random.Random(seed))
    ]


def make_manifest(runs: int = 3, twisted_runs: int = 1) -> dict:
    """run_manifest.json without the file hashes, which write_sample() adds."""
    return {
        "run_id": "sample",
        "model": MODEL,
        "benchmark": BENCHMARK,
        "claimed_accuracy": CLAIMED_ACCURACY,
        "prompt": "sample",
        "temperature": 0.0,
        "originals_runs": runs,
        "twisted_runs": twisted_runs,
    }


def generate(
    items: int = 200, runs: int = 3, twisted_runs: int = 1, seed: int = 42
) -> tuple[list[dict], list[dict]]:
    """Return (records, validated) in the shared-contract formats."""
    if items < 1 or runs < 1 or twisted_runs < 0:
        raise ValueError("items and runs must be at least 1, twisted-runs at least 0")
    if twisted_runs > runs:
        raise ValueError("twisted-runs cannot exceed runs: each twisted run needs its original run")

    rng = random.Random(seed)
    records: list[dict] = []
    validated: list[dict] = []

    def add_record(item_id: str, variant_id: str | None, run: int, answer: int, right: bool) -> None:
        if rng.random() < NULL_RATE:
            correct, extracted, output = None, None, "I am not sure how to solve this."
        else:
            correct = right
            extracted = str(answer if right else answer + rng.randint(1, 9))
            output = f"Working through it step by step. Answer: {extracted}"
        records.append(
            {
                "record_id": f"r-{len(records) + 1:06d}",
                "item_id": item_id,
                "variant_id": variant_id,
                "kind": "original" if variant_id is None else "twisted",
                "model": MODEL,
                "run": run,
                "model_output": output,
                "extracted_answer": extracted,
                "correct": correct,
                "failure_type": None,
            }
        )

    # Whether an original was right is kept even when its record is null, so
    # twisted answers can use it.
    sample_items = _make_items(items, runs, rng)

    for run in range(1, runs + 1):
        for item_id, _, answer, rights in sample_items:
            add_record(item_id, None, run, answer, rights[run - 1])

    for setting in TWISTS:
        for item_id, question, answer, rights in sample_items:
            variant_id = f"{item_id}__{setting.twist}__{setting.strength}__{seed}"
            status = rng.choices(list(STATUS_WEIGHTS), weights=list(STATUS_WEIGHTS.values()))[0]
            validated.append(
                {
                    "variant_id": variant_id,
                    "item_id": item_id,
                    "twist": setting.twist,
                    "family": "safe",
                    "strength": setting.strength,
                    "seed": seed,
                    "control": setting.control,
                    "question": _twist_question(question, setting, rng),
                    "answer": str(answer),
                    "answer_changed": False,
                    "validator_status": status,
                    "validator_notes": STATUS_NOTES[status],
                }
            )
            for run in range(1, twisted_runs + 1):
                p_right = 1 - setting.p_down if rights[run - 1] else setting.p_up
                add_record(item_id, variant_id, run, answer, rng.random() < p_right)

    return records, validated


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    # newline="\n" keeps the bytes the same on Windows and elsewhere.
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_sample(
    out_dir: str | Path,
    records: list[dict],
    validated: list[dict],
    items: list[dict],
    manifest: dict,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "records.jsonl", records)
    _write_jsonl(out_dir / "validated.jsonl", validated)
    _write_jsonl(out_dir / "items.jsonl", items)
    manifest = {
        **manifest,
        "files": {
            name: hashlib.sha256((out_dir / name).read_bytes()).hexdigest()
            for name in ("records.jsonl", "validated.jsonl", "items.jsonl")
        },
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    (out_dir / "NOTE.txt").write_text(NOTE + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate fake Module 4 input files.")
    parser.add_argument("--items", type=int, default=200)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--twisted-runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("runs") / "sample")
    args = parser.parse_args(argv)

    try:
        records, validated = generate(args.items, args.runs, args.twisted_runs, args.seed)
    except ValueError as error:
        parser.error(str(error))
    write_sample(
        args.out_dir,
        records,
        validated,
        generate_items(args.items, args.runs, args.seed),
        make_manifest(args.runs, args.twisted_runs),
    )

    n_original = sum(r["kind"] == "original" for r in records)
    n_null = sum(r["correct"] is None for r in records)
    statuses = ", ".join(
        f"{sum(v['validator_status'] == status for v in validated)} {status}"
        for status in STATUS_WEIGHTS
    )
    print(
        f"{NOTE}: {n_original} original + {len(records) - n_original} twisted records "
        f"({n_null} null), {len(validated)} variants ({statuses}) -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()

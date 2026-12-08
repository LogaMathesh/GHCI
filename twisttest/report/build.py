"""Build report.json from the saved records.

    python -m twisttest.report.build --records runs/sample/records.jsonl --validated runs/sample/validated.jsonl --out runs/sample
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from twisttest.analysis.failures import pick_examples
from twisttest.analysis.io import read_json, read_jsonl
from twisttest.analysis.labels import explain_label, label_row
from twisttest.analysis.noise import noise_floor
from twisttest.analysis.stats import analyze, pair_records, wilson

STATUSES = ("passed", "flagged", "rejected", "unverified")
SHARED_QUESTIONS_NOTE = (
    "runs share the same questions, so this range is slightly narrow when there are several runs"
)


def _json_ready(value: object) -> object:
    """The value as JSON will hold it: string keys, lists, and null for NaN or Infinity."""
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _optional(path: str | Path | None, default: Path | None = None) -> Path | None:
    """The given path, or else the default, if that file exists."""
    path = default if path is None else Path(path)
    return path if path is not None and path.is_file() else None


def _claimed_accuracy(manifest_path: Path | None) -> float | None:
    if manifest_path is None:
        return None
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict):
        raise ValueError(f"{manifest_path}: expected a JSON object")
    claimed = manifest.get("claimed_accuracy")
    if claimed is None:
        return None
    if isinstance(claimed, bool) or not isinstance(claimed, (int, float)) or not 0 <= claimed <= 1:
        raise ValueError(
            f"{manifest_path}: claimed_accuracy must be a fraction from 0 to 1, got {claimed!r}"
        )
    return float(claimed)


def _reproduced(records: list[dict]) -> dict:
    by_run: dict = {}
    for record in records:
        if record["kind"] == "original":
            answers = by_run.setdefault(record["run"], [])
            if record["correct"] is not None:
                answers.append(record["correct"])
    pooled = [correct for answers in by_run.values() for correct in answers]
    return {
        "accuracy": sum(pooled) / len(pooled) if pooled else None,
        "ci": wilson(sum(pooled), len(pooled)) if pooled else None,
        "n": len(pooled),
        "per_run": {
            run: sum(by_run[run]) / len(by_run[run]) if by_run[run] else None
            for run in sorted(by_run)
        },
        "note": SHARED_QUESTIONS_NOTE,
    }


def _limitations(noise: dict, n_twisted_runs: int, is_sample: bool) -> list[str]:
    limitations = []
    if noise["available"]:
        limitations.append("Noise was measured on original questions only.")
    elif noise["n_runs"] == 1:
        limitations.append("Noise floor unavailable: only one original run.")
    elif noise["n_runs"] == 0:
        limitations.append("Noise floor unavailable: no original runs.")
    else:
        limitations.append(
            "Noise floor unavailable: no question has a readable answer in every original run."
        )
    if n_twisted_runs > 1:
        limitations.append(
            "Several twisted runs: pairs share the same questions, so the pooled p-values are "
            "slightly optimistic."
        )
    if is_sample:
        limitations.append("SAMPLE DATA, NOT A REAL RESULT.")
    limitations.append(
        "Twists labelled inside the noise or not clearly real should not be read as proof the "
        "model is robust."
    )
    return limitations


def build_report(
    records_path: str | Path,
    validated_path: str | Path,
    items_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
    validator_summary_path: str | Path | None = None,
    handcheck_path: str | Path | None = None,
    seed: int = 42,
) -> dict:
    """The report as a dict holding exactly what report.json will hold.

    items_path and manifest_path default to items.jsonl and run_manifest.json
    in the folder of records_path. Any optional file that does not exist leaves
    null in its place. Raises FileNotFoundError if records or validated is
    missing, and ValueError if a file that exists has invalid content.
    """
    records_path, validated_path = Path(records_path), Path(validated_path)
    for name, path in (("records", records_path), ("validated", validated_path)):
        if not path.is_file():
            raise FileNotFoundError(f"{name} file not found: {path}")
    folder = records_path.parent
    items_file = _optional(items_path, folder / "items.jsonl")
    manifest_file = _optional(manifest_path, folder / "run_manifest.json")
    summary_file = _optional(validator_summary_path)
    handcheck_file = _optional(handcheck_path)
    note_file = _optional(folder / "NOTE.txt")

    records, validated = read_jsonl(records_path), read_jsonl(validated_path)
    items = {row["item_id"]: row for row in read_jsonl(items_file)} if items_file else None
    claimed = _claimed_accuracy(manifest_file)
    is_sample = note_file is not None and "SAMPLE" in note_file.read_text(
        encoding="utf-8", errors="replace"
    )

    noise = noise_floor(records)
    rows = [
        {**row, "label": label_row(row, noise), "reason": explain_label(row, noise)}
        for row in analyze(records, validated)
    ]
    _, counters = pair_records(records, validated)
    reproduced = _reproduced(records)

    status_counts = dict.fromkeys(STATUSES, 0)
    for variant in validated:
        status = variant["validator_status"]
        status_counts[status] = status_counts.get(status, 0) + 1

    return _json_ready(
        {
            "claim": {
                "claimed_accuracy": claimed,
                "source": manifest_file.name if claimed is not None else None,
                "difference_vs_reproduced": (
                    reproduced["accuracy"] - claimed
                    if claimed is not None and reproduced["accuracy"] is not None
                    else None
                ),
            },
            "reproduced": reproduced,
            "twists": [row for row in rows if not row["control"]],
            "controls": [row for row in rows if row["control"]],
            "noise": noise,
            "examples": pick_examples(records, validated, items, rows, seed=seed),
            "validator": {
                "status_counts": status_counts,
                "summary": read_json(summary_file) if summary_file else None,
                "handcheck_rows": len(read_jsonl(handcheck_file)) if handcheck_file else None,
            },
            "run_info": {
                "models": sorted({record["model"] for record in records}),
                "n_items": len({record["item_id"] for record in records}),
                "n_original_runs": counters["n_original_runs"],
                "n_twisted_runs": counters["n_twisted_runs"],
                # not_passed counts variants; the other three count twisted records.
                "dropped": {
                    "excluded_null": counters["n_excluded_null"],
                    "unmatched": counters["n_unmatched"],
                    "not_passed": counters["n_skipped_not_passed"],
                    "unknown_variant": counters["n_unknown_variant"],
                },
                "is_sample": is_sample,
                "limitations": _limitations(noise, counters["n_twisted_runs"], is_sample),
            },
        }
    )


def write_report(report: dict, out_dir: str | Path) -> Path:
    """Write out_dir/report.json and return its path."""
    path = Path(out_dir) / "report.json"
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build report.json from saved records.")
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--validated", type=Path, required=True)
    parser.add_argument("--items", type=Path, help="default: items.jsonl next to --records")
    parser.add_argument("--manifest", type=Path, help="default: run_manifest.json next to --records")
    parser.add_argument("--validator-summary", type=Path)
    parser.add_argument("--handcheck", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="folder for report.json")
    parser.add_argument("--seed", type=int, default=42, help="seed for choosing the examples")
    args = parser.parse_args(argv)

    for path in (args.items, args.manifest, args.validator_summary, args.handcheck):
        if path is not None and not path.is_file():
            print(f"warning: {path} not found, continuing without it", file=sys.stderr)
    try:
        report = build_report(
            args.records,
            args.validated,
            args.items,
            args.manifest,
            args.validator_summary,
            args.handcheck,
            args.seed,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    print(f"wrote {write_report(report, args.out)}")


if __name__ == "__main__":
    main()

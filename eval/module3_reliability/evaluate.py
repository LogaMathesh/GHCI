"""Reproducible reliability evaluation harness for Module 3 (Variant Validator).

Positive class = ``meaning_changing`` variants (should be caught by the validator).
Negative class = ``valid`` variants (should pass the validator).

Reports metrics separately for:
  1. ``rejected_only``: only status == "rejected" counts as detected.
  2. ``rejected_or_flagged``: status in {"rejected", "flagged"} counts as detected.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as a script
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from twisttest.checks.rules import run_rule_checks  # noqa: E402

DEFAULT_DATASET = Path("eval/module3_reliability/dataset.jsonl")
DEFAULT_OUT = Path("eval/module3_reliability/baseline_results.json")


def load_dataset(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            tid = obj["test_id"]
            if tid in seen_ids:
                raise ValueError(f"Duplicate test_id '{tid}' at line {line_no}")
            seen_ids.add(tid)
            if obj["ground_truth_label"] not in {"meaning_changing", "valid"}:
                raise ValueError(f"Invalid label at line {line_no}: {obj['ground_truth_label']}")
            rows.append(obj)
    return rows


def compute_metrics(tp: int, fp: int, tn: int, fn: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "detection_rate": round(recall, 4),
        "false_positive_rate": round(fpr, 4),
        "f1_score": round(f1, 4),
    }


def evaluate(dataset_path: Path) -> dict[str, Any]:
    rows = load_dataset(dataset_path)
    status_by_label: dict[str, Counter[str]] = {
        "meaning_changing": Counter(),
        "valid": Counter(),
    }
    by_change_type: dict[str, Counter[str]] = defaultdict(Counter)
    records: list[dict[str, Any]] = []

    for row in rows:
        res = run_rule_checks(row["original_question"], row["modified_question"])
        label = row["ground_truth_label"]
        status_by_label[label][res.status] += 1
        by_change_type[row["change_type"]][f"{label}:{res.status}"] += 1
        records.append(
            {
                "test_id": row["test_id"],
                "change_type": row["change_type"],
                "ground_truth_label": label,
                "expected_behavior": row["expected_behavior"],
                "validator_status": res.status,
                "validator_passed": res.passed,
                "validator_reason": res.reason,
                "original_question": row["original_question"],
                "modified_question": row["modified_question"],
                "explanation": row["explanation"],
            }
        )

    # Mode 1: rejected-only
    tp_rej = status_by_label["meaning_changing"]["rejected"]
    fn_rej = (
        status_by_label["meaning_changing"]["passed"]
        + status_by_label["meaning_changing"]["flagged"]
        + status_by_label["meaning_changing"]["unverified"]
    )
    fp_rej = status_by_label["valid"]["rejected"]
    tn_rej = (
        status_by_label["valid"]["passed"]
        + status_by_label["valid"]["flagged"]
        + status_by_label["valid"]["unverified"]
    )

    # Mode 2: rejected-or-flagged
    tp_rf = (
        status_by_label["meaning_changing"]["rejected"]
        + status_by_label["meaning_changing"]["flagged"]
    )
    fn_rf = (
        status_by_label["meaning_changing"]["passed"]
        + status_by_label["meaning_changing"]["unverified"]
    )
    fp_rf = (
        status_by_label["valid"]["rejected"]
        + status_by_label["valid"]["flagged"]
    )
    tn_rf = (
        status_by_label["valid"]["passed"]
        + status_by_label["valid"]["unverified"]
    )

    return {
        "dataset_path": str(dataset_path),
        "total_cases": len(rows),
        "meaning_changing_count": sum(status_by_label["meaning_changing"].values()),
        "valid_count": sum(status_by_label["valid"].values()),
        "status_counts_by_label": {k: dict(v) for k, v in status_by_label.items()},
        "rejected_only": compute_metrics(tp_rej, fp_rej, tn_rej, fn_rej),
        "rejected_or_flagged": compute_metrics(tp_rf, fp_rf, tn_rf, fn_rf),
        "by_change_type": {k: dict(v) for k, v in sorted(by_change_type.items())},
        "cases": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    report = evaluate(args.dataset)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Dataset: {report['total_cases']} cases "
          f"({report['meaning_changing_count']} meaning_changing, {report['valid_count']} valid)")
    print("Status breakdown:", report["status_counts_by_label"])
    print("\n--- Rejected-only ---")
    for k, v in report["rejected_only"].items():
        print(f"  {k}: {v}")
    print("\n--- Rejected-or-flagged ---")
    for k, v in report["rejected_or_flagged"].items():
        print(f"  {k}: {v}")

    print("\n--- By change_type ---")
    for ctype, counts in report["by_change_type"].items():
        print(f"  {ctype:24s}: {counts}")

    print("\n--- False Positives (valid not passed) ---")
    for c in report["cases"]:
        if c["ground_truth_label"] == "valid" and c["validator_status"] != "passed":
            print(f"  {c['test_id']} [{c['change_type']}] -> {c['validator_status']}: {c['validator_reason']}")

    print("\n--- Flagged meaning-changing (not rejected) ---")
    for c in report["cases"]:
        if c["ground_truth_label"] == "meaning_changing" and c["validator_status"] == "flagged":
            print(f"  {c['test_id']} [{c['change_type']}] -> flagged: {c['validator_reason']}")

    print(f"\nSaved full results to {args.out}")


if __name__ == "__main__":
    main()

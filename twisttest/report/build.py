"""Build report.json and report.html from the saved records.

    python -m twisttest.report.build --run-dir runs/sample
    python -m twisttest.report.build --records PATH --validated PATH --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

from twisttest.analysis.failures import pick_examples
from twisttest.analysis.io import read_json, read_jsonl
from twisttest.analysis.labels import explain_label, label_row
from twisttest.analysis.noise import noise_floor
from twisttest.analysis.stats import analyze, pair_records, strength_sort_key, wilson
from twisttest.report.html import render_html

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


def _read_rows(path: Path) -> list[dict]:
    """The rows of a JSONL input file. An empty file is an error, never an empty report."""
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"{path}: the file is empty (no JSON lines)")
    return rows


def _read_manifest(path: Path | None) -> dict:
    manifest = read_json(path) if path else {}
    if not isinstance(manifest, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return manifest


def check_manifest(manifest: dict, found: bool, inputs: dict[str, Path | None]) -> dict:
    """Compare the input files with the hashes in the manifest's "files" object.

    inputs maps the standard file name to the file used for it, or None. A hash
    is a sha256 or a prefix of at least 12 hex characters; anything else cannot
    be compared, so that file counts as unverified.
    """
    hashes = manifest.get("files")
    if not isinstance(hashes, dict):
        hashes = {}
    check: dict = {"checked": [], "mismatched": [], "unverified": [], "manifest_found": found}
    for name, path in inputs.items():
        if path is None:
            continue
        expected = hashes.get(name)
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{12,64}", expected):
            check["unverified"].append(name)
        elif hashlib.sha256(path.read_bytes()).hexdigest().startswith(expected.lower()):
            check["checked"].append(name)
        else:
            check["mismatched"].append(name)
    return check


def claimed_accuracy(manifest: dict, manifest_path: Path | None) -> float | None:
    """The manifest's claimed accuracy, or None. Raises ValueError if it is not a fraction."""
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


def _limitations(
    noise: dict, n_twisted_runs: int, is_sample: bool, n_stress_flagged: int, check: dict
) -> list[str]:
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
    if n_stress_flagged:
        limitations.append(
            f"{n_stress_flagged} twist(s) marked as control by the generator were treated as "
            "stress tests (family stress_test)."
        )
    if not check["manifest_found"]:
        limitations.append(
            "No run manifest found: input files were not verified as belonging to one run."
        )
    elif check["unverified"]:
        limitations.append(
            f"No hash recorded for {', '.join(check['unverified'])}: not verified."
        )
    if check["mismatched"]:
        limitations.append(
            f"Hash mismatch for {', '.join(check['mismatched'])}: these files may come from "
            "different runs."
        )
    if is_sample:
        limitations.append("SAMPLE DATA, NOT A REAL RESULT.")
    limitations.append(
        "Twists labelled inside the noise or not clearly real should not be read as proof the "
        "model is robust."
    )
    return limitations


def build_report(
    records_path: str | Path | None = None,
    validated_path: str | Path | None = None,
    items_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
    validator_summary_path: str | Path | None = None,
    handcheck_path: str | Path | None = None,
    seed: int = 42,
    run_dir: str | Path | None = None,
) -> dict:
    """The report as a dict holding exactly what report.json will hold.

    With run_dir, every path not given is looked up in that folder by its
    standard name. Without it, records_path and validated_path are needed, and
    only items.jsonl and run_manifest.json are looked up, next to records_path.

    A file that does not match its hash in the manifest is reported in
    run_info, never an error. Any optional file that does not exist leaves
    null in its place. Raises FileNotFoundError if records or validated is
    missing, and ValueError naming the file (and line) if a file that exists is empty or
    has invalid content.
    """
    if run_dir is not None:
        folder = Path(run_dir)
        records_path = folder / "records.jsonl" if records_path is None else records_path
        validated_path = folder / "validated.jsonl" if validated_path is None else validated_path
    elif records_path is None or validated_path is None:
        raise ValueError("give run_dir, or both the records and validated paths")
    else:
        folder = Path(records_path).parent
    records_path, validated_path = Path(records_path), Path(validated_path)
    for name, path in (("records", records_path), ("validated", validated_path)):
        if not path.is_file():
            raise FileNotFoundError(f"{name} file not found: {path}")
    items_file = _optional(items_path, folder / "items.jsonl")
    manifest_file = _optional(manifest_path, folder / "run_manifest.json")
    summary_file = _optional(
        validator_summary_path, folder / "validator_summary.json" if run_dir is not None else None
    )
    handcheck_file = _optional(
        handcheck_path, folder / "handcheck.jsonl" if run_dir is not None else None
    )
    note_file = _optional(records_path.parent / "NOTE.txt")

    records, validated = _read_rows(records_path), _read_rows(validated_path)
    items = {row["item_id"]: row for row in _read_rows(items_file)} if items_file else None
    manifest = _read_manifest(manifest_file)
    claimed = claimed_accuracy(manifest, manifest_file)
    manifest_check = check_manifest(
        manifest,
        manifest_file is not None,
        {
            "records.jsonl": records_path,
            "validated.jsonl": validated_path,
            "items.jsonl": items_file,
            "validator_summary.json": summary_file,
            "handcheck.jsonl": handcheck_file,
        },
    )
    is_sample = note_file is not None and "SAMPLE" in note_file.read_text(
        encoding="utf-8", errors="replace"
    )

    noise = noise_floor(records)
    rows = [
        {**row, "label": label_row(row, noise), "reason": explain_label(row, noise)}
        for row in analyze(records, validated)
    ]
    rows.sort(key=lambda r: (r["family"] or "", r["twist"], strength_sort_key(r["strength"])))
    stress_flagged = {
        row["twist"] for row in rows if row["control_flag_from_generator"] and not row["control"]
    }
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
                "handcheck_rows": len(_read_rows(handcheck_file)) if handcheck_file else None,
            },
            "run_info": {
                "run_id": manifest.get("run_id"),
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
                "manifest_check": manifest_check,
                "limitations": _limitations(
                    noise,
                    counters["n_twisted_runs"],
                    is_sample,
                    len(stress_flagged),
                    manifest_check,
                ),
            },
        }
    )


def write_report(report: dict, out_dir: str | Path, html: bool = True) -> list[Path]:
    """Write report.json, and report.html unless html is False. Returns the paths written."""
    out_dir = Path(out_dir)
    texts = {"report.json": json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"}
    if html:
        texts["report.html"] = render_html(report)
    # Encode everything first, so bad text leaves any earlier report untouched.
    contents = {out_dir / name: text.encode("utf-8") for name, text in texts.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    for path, content in contents.items():
        path.write_bytes(content)
    return list(contents)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the report from saved records.")
    parser.add_argument(
        "--run-dir", type=Path, help="folder holding the input files under their standard names"
    )
    parser.add_argument("--records", type=Path, help="required without --run-dir")
    parser.add_argument("--validated", type=Path, help="required without --run-dir")
    parser.add_argument(
        "--items", type=Path, help="default: items.jsonl in --run-dir or next to --records"
    )
    parser.add_argument(
        "--manifest", type=Path, help="default: run_manifest.json in --run-dir or next to --records"
    )
    parser.add_argument("--validator-summary", type=Path)
    parser.add_argument("--handcheck", type=Path)
    parser.add_argument("--out", type=Path, help="folder for the report (default: --run-dir)")
    parser.add_argument("--seed", type=int, default=42, help="seed for choosing the examples")
    parser.add_argument("--no-html", action="store_true", help="write only report.json")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit with code 1, after writing, on a hash mismatch or a missing manifest",
    )
    args = parser.parse_args(argv)
    if args.run_dir is None and None in (args.records, args.validated, args.out):
        parser.error("give --run-dir, or all of --records, --validated and --out")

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
            args.run_dir,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    out_dir = args.out or args.run_dir
    for path in write_report(report, out_dir, html=not args.no_html):
        print(f"wrote {path}")
    if args.no_html and (out_dir / "report.html").exists():
        print(f"warning: {out_dir / 'report.html'} is from an earlier build", file=sys.stderr)

    check = report["run_info"]["manifest_check"]
    if args.strict and (check["mismatched"] or not check["manifest_found"]):
        problem = (
            f"hash mismatch for {', '.join(check['mismatched'])}"
            if check["manifest_found"]
            else "no run manifest found"
        )
        sys.exit(f"error (--strict): {problem}")


if __name__ == "__main__":
    main()

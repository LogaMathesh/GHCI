"""Module 4 fixes for the pipeline: is_control uses family only, and the report
build stops with a short error (file and line) on missing, empty or invalid files."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from twisttest.analysis.io import read_json
from twisttest.analysis.stats import is_control
from twisttest.report.build import build_report, main

SAMPLE = Path(__file__).resolve().parents[1] / "runs" / "sample"


# --- is_control ------------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("variant", "expected"),
    [
        ({"control": True, "family": "safe"}, True),
        ({"control": True}, True),
        ({"control": False, "family": "safe"}, False),
        ({"control": True, "family": "stress_test"}, False),
        ({"control": True, "family": "stress_test", "category": "meaning_preserving"}, False),
        # category is not consulted: only family makes a stress test
        ({"control": True, "family": "safe", "category": "stress_test"}, True),
        ({"control": False, "family": "stress_test"}, False),
        ({"control": "true", "family": "safe"}, False),
    ],
)
def test_is_control_uses_control_and_family_only(variant, expected):
    assert is_control(variant) is expected


# --- build: short errors ------------------------------------------------------------------------

def make_run(tmp_path: Path) -> Path:
    """A small valid run folder: 2 items, 2 original runs, one passed spacing control."""
    run = tmp_path / "run"
    run.mkdir()
    items = [{"item_id": f"i{i}", "benchmark": "gsm8k", "question": f"q{i}", "answer": "1"} for i in range(2)]
    validated = [{
        "variant_id": f"i{i}__spacing__1.0__42", "item_id": f"i{i}", "twist": "spacing", "family": "safe",
        "strength": 1.0, "seed": 42, "control": True, "question": f"q {i}", "answer": "1",
        "answer_changed": False, "validator_status": "passed", "validator_notes": "",
    } for i in range(2)]
    records = []
    for i in range(2):
        for run_number in (1, 2):
            records.append({"record_id": f"i{i}__run{run_number}", "item_id": f"i{i}", "variant_id": None,
                            "kind": "original", "model": "m", "run": run_number, "model_output": "Answer: 1",
                            "extracted_answer": "1", "correct": True, "failure_type": None})
        records.append({"record_id": f"i{i}__spacing__1.0__42__run1", "item_id": f"i{i}",
                        "variant_id": f"i{i}__spacing__1.0__42", "kind": "twisted", "model": "m", "run": 1,
                        "model_output": "Answer: 1", "extracted_answer": "1", "correct": True, "failure_type": None})
    for name, rows in (("items.jsonl", items), ("validated.jsonl", validated), ("records.jsonl", records)):
        (run / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return run


def test_valid_run_builds(tmp_path):
    report = build_report(run_dir=make_run(tmp_path))
    assert report["reproduced"]["accuracy"] == 1.0


def run_cli(run: Path, capsys) -> str:
    with pytest.raises(SystemExit) as stop:
        main(["--run-dir", str(run), "--no-html"])
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err
    return err.strip().splitlines()[-1]


@pytest.mark.parametrize("name", ["records.jsonl", "validated.jsonl"])
def test_missing_required_file(tmp_path, capsys, name):
    run = make_run(tmp_path)
    (run / name).unlink()
    line = run_cli(run, capsys)
    assert "file not found" in line and name in line


@pytest.mark.parametrize("name", ["records.jsonl", "validated.jsonl", "items.jsonl", "handcheck.jsonl"])
@pytest.mark.parametrize("content", ["", "\n  \n"])
def test_empty_jsonl_file(tmp_path, capsys, name, content):
    run = make_run(tmp_path)
    (run / name).write_text(content, encoding="utf-8")
    line = run_cli(run, capsys)
    assert line.endswith(f"{name}: the file is empty (no JSON lines)")


@pytest.mark.parametrize("name", ["run_manifest.json", "validator_summary.json"])
def test_empty_json_file(tmp_path, capsys, name):
    run = make_run(tmp_path)
    (run / name).write_text("", encoding="utf-8")
    assert run_cli(run, capsys).endswith(f"{name}: the file is empty")


@pytest.mark.parametrize("name", ["records.jsonl", "validated.jsonl", "items.jsonl"])
def test_invalid_jsonl_line_names_file_and_line(tmp_path, capsys, name):
    run = make_run(tmp_path)
    lines = (run / name).read_text(encoding="utf-8").splitlines()
    lines.insert(1, "{not json")
    (run / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    line = run_cli(run, capsys)
    assert f"{name}, line 2: invalid JSON" in line


def test_non_object_jsonl_line(tmp_path, capsys):
    run = make_run(tmp_path)
    with (run / "records.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("[1, 2]\n")
    assert "records.jsonl, line 7: expected a JSON object, got list" in run_cli(run, capsys)


def test_invalid_json_file_names_line(tmp_path, capsys):
    run = make_run(tmp_path)
    (run / "run_manifest.json").write_text('{\n  "model": "m",\n  oops\n}\n', encoding="utf-8")
    assert "run_manifest.json, line 3: invalid JSON" in run_cli(run, capsys)


def test_read_json_errors(tmp_path):
    empty = tmp_path / "a.json"
    empty.write_text("   ", encoding="utf-8")
    with pytest.raises(ValueError, match=r"a\.json: the file is empty"):
        read_json(empty)
    bad = tmp_path / "b.json"
    bad.write_text('{"a": 1,\n"b": }', encoding="utf-8")
    with pytest.raises(ValueError, match=r"b\.json, line 2: invalid JSON"):
        read_json(bad)


@pytest.mark.skipif(not SAMPLE.is_dir(), reason="runs/sample is not present")
def test_sample_run_still_builds(tmp_path):
    run = tmp_path / "sample"
    shutil.copytree(SAMPLE, run)
    assert build_report(run_dir=run)["run_info"]["n_items"] > 0


@pytest.mark.parametrize("name", ["items.jsonl", "handcheck.jsonl"])
def test_checker_verdict_matches_build_for_empty_files(tmp_path, capsys, name):
    from tools.check_files import ERROR, check_run, format_problems

    run = make_run(tmp_path)
    (run / name).write_text("", encoding="utf-8")
    names = ("records.jsonl", "validated.jsonl", "items.jsonl", "handcheck.jsonl")
    paths = {n: run / n for n in names if (run / n).is_file()}
    problems = check_run(paths)
    assert [(p.severity, p.file, p.code) for p in problems if p.code == "empty_file"] == [(ERROR, name, "empty_file")]
    assert format_problems(problems, paths).endswith("Module 4 can build the report: NO.")
    with pytest.raises(ValueError, match="the file is empty"):
        build_report(run_dir=run)

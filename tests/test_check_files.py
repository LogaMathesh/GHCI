import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tools.check_files import FILE_NAMES, check_run, format_problems, main
from tools.make_sample_records import main as make_sample
from twisttest.analysis.io import read_jsonl
from twisttest.report.build import build_report

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "module2_sample.jsonl"
RECORDS, VALIDATED, ITEMS, VARIANTS = "records.jsonl", "validated.jsonl", "items.jsonl", "variants.jsonl"
MANIFEST, CROSS = "run_manifest.json", "cross-file checks"
OWNER = {RECORDS: "Module 1", ITEMS: "Module 1", VARIANTS: "Module 2", VALIDATED: "Module 3",
         "validator_summary.json": "Module 3", "handcheck.jsonl": "Module 3",
         MANIFEST: "Integration", CROSS: "Integration"}
N_ITEMS, N_RUNS = 10, 3
FIRST_TWISTED = N_ITEMS * N_RUNS  # index of the first twisted record


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture(scope="session")
def good_rows(tmp_path_factory):
    """Rows of a faultless run where every variant passed, so that a fault has no side effects."""
    folder = tmp_path_factory.mktemp("good")
    make_sample(["--items", str(N_ITEMS), "--runs", str(N_RUNS), "--out-dir", str(folder)])
    rows = {name: read_jsonl(folder / name) for name in (RECORDS, VALIDATED, ITEMS)}
    for row in rows[VALIDATED]:
        row.update(validator_status="passed", validator_notes="")
    rows[VARIANTS] = [{k: v for k, v in row.items() if not k.startswith("validator_")}
                      for row in rows[VALIDATED]]
    rows[MANIFEST] = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    return json.dumps(rows)


@pytest.fixture
def rows(good_rows):
    return json.loads(good_rows)


def write_run(folder, rows):
    """Write the files, with a manifest whose hashes match them."""
    folder.mkdir(exist_ok=True)
    files = {}
    for name in (RECORDS, VALIDATED, ITEMS, VARIANTS):
        write_rows(folder / name, rows[name])
        files[name] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    manifest = {**rows[MANIFEST], "files": files}
    (folder / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")


def check(folder):
    paths = {name: folder / name for name in FILE_NAMES if (folder / name).exists()}
    problems = check_run(paths)
    return problems, format_problems(problems, paths)


def facts(problems):
    return sorted((p.severity, p.file, p.code, p.count) for p in problems)


def assert_verdict_is_true(folder, problems, text):
    """The verdict against what Module 4 really does with the same files."""
    if "report: YES" in text:
        build_report(run_dir=folder)
    else:
        assert any(p.severity == "ERROR" for p in problems)
    if {"several_models", "mixed_control"} & {p.code for p in problems}:
        with pytest.raises(ValueError):
            build_report(run_dir=folder)


def change(name, index, **fields):
    return lambda rows: rows[name][index].update(fields)


def remove(name, index, field):
    return lambda rows: rows[name][index].pop(field)


def repeat(name, index):
    return lambda rows: rows[name].append(dict(rows[name][index]))


def stress_control(name, **fields):
    """Mark one whole twist group as a stress test that is also flagged as a control."""
    def apply(rows):
        for row in rows[name][:N_ITEMS]:
            row.update(control=True, **fields)
    return apply


def no_controls(rows):
    for row in rows[VALIDATED]:
        row["control"] = False


def none_passed(rows):
    for row in rows[VALIDATED]:
        row["validator_status"] = "flagged"


def rename_runs(old, new):
    def apply(rows):
        for row in rows[RECORDS]:
            if row["run"] == old:
                row["run"] = new
    return apply


def both(*changes):
    def apply(rows):
        for one in changes:
            one(rows)
    return apply


E, W = "ERROR", "WARNING"
T = FIRST_TWISTED
# What else Module 4's inputs lack once one twisted record is not usable.
ONE_UNASKED = [(W, CROSS, "passed_without_record", 1), (W, CROSS, "incomplete_run", 1)]

# name: (fault, problems expected, texts the message of the first one must contain)
FAULTS = {
    # records.jsonl
    **{f"record without {field}": (remove(RECORDS, 0, field), [(E, RECORDS, f"missing_{field}", 1)],
                                   [f"1 line has no {field} field", "First lines: 1."])
       for field in ("model", "correct")},
    "record without kind": (remove(RECORDS, N_ITEMS * 2, "kind"), [(E, RECORDS, "missing_kind", 1)], []),
    "record without item_id": (
        remove(RECORDS, N_ITEMS * 2, "item_id"), [(E, RECORDS, "missing_item_id", 1)], []),
    "record without run": (
        remove(RECORDS, N_ITEMS * 2, "run"), [(E, RECORDS, "missing_run", 1)], []),
    "item_id number": (
        change(RECORDS, N_ITEMS * 2, item_id=5), [(E, RECORDS, "bad_item_id", 1)], ["a number (5)"]),
    "correct string": (
        change(RECORDS, 3, correct="true"), [(E, RECORDS, "bad_correct", 1)],
        ['1 line has correct as a string ("true"). Use true without quotes. First lines: 4.']),
    "correct number": (
        change(RECORDS, 3, correct=1), [(E, RECORDS, "bad_correct", 1)], ["a number (1)"]),
    "run string": (
        change(RECORDS, N_ITEMS * 2, run="1"), [(E, RECORDS, "bad_run", 1)], ['a string ("1")']),
    "run float": (change(RECORDS, N_ITEMS * 2, run=1.0), [(E, RECORDS, "bad_run", 1)], ["(1.0)"]),
    "run bool": (change(RECORDS, N_ITEMS * 2, run=True), [(E, RECORDS, "bad_run", 1)], ["(true)"]),
    "run zero": (change(RECORDS, N_ITEMS * 2, run=0), [(E, RECORDS, "bad_run", 1)], ["(0)"]),
    "kind orig": (
        change(RECORDS, N_ITEMS * 2, kind="orig"), [(E, RECORDS, "bad_kind", 1)],
        ['"orig"', 'Use "original" or "twisted"']),
    "original with variant_id": (
        change(RECORDS, 0, variant_id="v"), [(E, RECORDS, "original_with_variant_id", 1)], ["Use null"]),
    **{f"twisted with variant_id {value!r}": (
        change(RECORDS, T, variant_id=value),
        [(E, RECORDS, "twisted_without_variant_id", 1), *ONE_UNASKED], [])
       for value in (None, "")},
    "twisted without variant_id": (
        remove(RECORDS, T, "variant_id"),
        [(E, RECORDS, "twisted_without_variant_id", 1), *ONE_UNASKED], []),
    "duplicate original": (
        repeat(RECORDS, 0), [(E, RECORDS, "duplicate_original", 1)], ['"sample-0", run 1']),
    "duplicate twisted": (repeat(RECORDS, T), [(E, RECORDS, "duplicate_twisted", 1)], []),
    **{f"record without {field}": (
        remove(RECORDS, 0, field), [(W, RECORDS, f"missing_{field}", 1)], [])
       for field in ("record_id", "model_output", "extracted_answer", "failure_type")},
    "null correct with an answer": (
        change(RECORDS, 0, correct=None, extracted_answer="5"),
        [(W, RECORDS, "answer_without_correct", 1)], []),
    "correct without an answer": (
        change(RECORDS, 0, correct=False, extracted_answer=None),
        [(W, RECORDS, "correct_without_answer", 1)], ["must be null, not false"]),
    "two models": (
        change(RECORDS, 4, model="other"), [(E, RECORDS, "several_models", 2)],
        ['"sample-model", "other"', "Module 4 stops on this"]),
    "run gap": (rename_runs(2, 5), [(W, RECORDS, "run_numbers", 1)], ["Found: 1, 3, 5."]),
    "twisted without original": (
        lambda rows: rows[RECORDS].pop(0),
        [(W, RECORDS, "twisted_without_original", 6)], ["6 lines have", "First lines: 30, 40, 50, 60, 70."]),
    # validated.jsonl
    "validated without variant_id": (
        remove(VALIDATED, 0, "variant_id"),
        [(E, VALIDATED, "missing_variant_id", 1), (E, CROSS, "unknown_variant", 1),
         (W, CROSS, "variant_not_validated", 1)], []),
    **{f"validated without {field}": (
        remove(VALIDATED, 0, field), [(E, VALIDATED, f"missing_{field}", 1)], [])
       for field in ("item_id", "twist", "strength", "control")},
    "validated without validator_status": (
        remove(VALIDATED, 0, "validator_status"), [(E, VALIDATED, "missing_validator_status", 1)], []),
    "status pass": (
        change(VALIDATED, 0, validator_status="pass"), [(E, VALIDATED, "bad_status", 1)],
        ['Values seen: "pass".', 'Did you mean "passed" instead of "pass"?']),
    "several wrong statuses": (
        both(change(VALIDATED, 0, validator_status="Passed"), change(VALIDATED, 1, validator_status="verified"),
             change(VALIDATED, 2, validator_status=None), change(VALIDATED, 3, validator_status="Passed")),
        [(E, VALIDATED, "bad_status", 4)],
        ['Values seen: "Passed", "verified", null.', 'Did you mean "passed" instead of "Passed"?']),
    "control string": (
        change(VALIDATED, 0, control="false"), [(E, VALIDATED, "bad_control", 1)], ['a string ("false")']),
    "strength null": (change(VALIDATED, 0, strength=None), [(E, VALIDATED, "bad_strength", 1)], ["as null"]),
    "duplicate validated variant_id": (
        repeat(VALIDATED, 0), [(E, VALIDATED, "duplicate_variant_id", 1)], ["First lines: 61."]),
    **{f"validated without {field}": (
        remove(VALIDATED, 0, field), [(W, VALIDATED, f"missing_{field}", 1)], [])
       for field in ("question", "answer", "answer_changed", "seed", "validator_notes")},
    "validated without family": (
        both(remove(VALIDATED, 0, "family"), change(VALIDATED, 0, category="x")),
        [(W, VALIDATED, "missing_family", 1)], []),
    "validated without category": (  # only the contract families may leave it out
        change(VALIDATED, 0, family="linguistic"), [(W, VALIDATED, "missing_category", 1)], []),
    # Only family "stress_test" makes a stress test; a category alone does not.
    "validated category stress_test alone is a control": (
        stress_control(VALIDATED, category="stress_test"), [], []),
    "validated stress test by family": (
        stress_control(VALIDATED, family="stress_test", category="x"),
        [(W, VALIDATED, "stress_test_control", N_ITEMS)],
        ["Stress tests are not controls; Module 4 treats them as normal twists"]),
    "no controls": (no_controls, [(W, VALIDATED, "no_controls", 1)], ["no harmless controls in this run"]),
    "answer changed but passed": (
        change(VALIDATED, 0, answer_changed=True), [(W, VALIDATED, "answer_changed", 1)], []),
    "answer changed and rejected": (
        change(VALIDATED, 0, answer_changed=True, validator_status="rejected"), [], []),
    "none passed": (none_passed, [(W, VALIDATED, "none_passed", 1)], []),
    "controls mixed in a group": (
        change(VALIDATED, 0, control=True), [(E, VALIDATED, "mixed_control", 1)],
        ['"typos" "0.05"', "Module 4 stops on this"]),
    "control flag mixed among stress tests": (
        both(stress_control(VALIDATED, family="stress_test", category="x"), change(VALIDATED, 0, control=False)),
        [(W, VALIDATED, "stress_test_control", N_ITEMS - 1), (W, VALIDATED, "mixed_control_flag", 1)], []),
    # between files
    "unknown variant": (
        change(RECORDS, T, variant_id="sample-0__typos__42__ab12"),
        [(E, CROSS, "unknown_variant", 1), *ONE_UNASKED],
        ['records.jsonl has "sample-0__typos__42__ab12"', 'validated.jsonl has "sample-0__typos__0.05__42"',
         f"First lines in records.jsonl: {T + 1}."]),
    "item_id mismatch": (
        change(RECORDS, T, item_id="sample-1"), [(E, CROSS, "item_id_mismatch", 1)],
        ['records.jsonl has "sample-1", validated.jsonl has "sample-0"']),
    "unasked variant": (
        lambda rows: rows[RECORDS].pop(T), ONE_UNASKED, ["First lines in validated.jsonl: 1."]),
    "partial second run": (
        lambda rows: rows[RECORDS].extend({**row, "run": 2} for row in rows[RECORDS][T:T + 15]),
        [(W, CROSS, "incomplete_run", 45)], ["twisted run 2 has a record for 25.0%", "(15 of 60)"]),
    "item missing from items": (
        lambda rows: rows[ITEMS].pop(0),
        [(W, CROSS, "record_item_unknown", 1), (W, CROSS, "validated_item_unknown", 1)], ['"sample-0"']),
    "variant not validated": (
        lambda rows: rows[VARIANTS].append({**rows[VARIANTS][0], "variant_id": "new"}),
        [(W, CROSS, "variant_not_validated", 1)], []),
    # items.jsonl
    "items without item_id": (
        remove(ITEMS, 0, "item_id"),
        [(E, ITEMS, "missing_item_id", 1), (W, CROSS, "record_item_unknown", 1),
         (W, CROSS, "validated_item_unknown", 1)], []),
    **{f"items without {field}": (remove(ITEMS, 0, field), [(E, ITEMS, f"missing_{field}", 1)], [])
       for field in ("question", "answer")},
    "items without benchmark": (
        remove(ITEMS, 0, "benchmark"), [(W, ITEMS, "missing_benchmark", 1)], []),
    "duplicate item": (repeat(ITEMS, 0), [(E, ITEMS, "duplicate_item_id", 1)], []),
    # variants.jsonl
    **{f"variants without {field}": (
        remove(VARIANTS, 0, field), [(E, VARIANTS, f"missing_{field}", 1)], [])
       for field in ("variant_id", "item_id", "twist", "strength", "control", "question", "answer")},
    "duplicate variant": (repeat(VARIANTS, 0), [(E, VARIANTS, "duplicate_variant_id", 1)], []),
    "variants stress test control": (
        change(VARIANTS, 0, control=True, family="stress_test", category="x"),
        [(W, VARIANTS, "stress_test_control", 1)], []),
    "variants category stress_test alone is a control": (
        change(VARIANTS, 0, control=True, category="stress_test"), [], []),
    "variants without family": (
        both(remove(VARIANTS, 0, "family"), change(VARIANTS, 0, category="x")),
        [(W, VARIANTS, "missing_family", 1)], []),
    "variants without category": (
        change(VARIANTS, 0, family="existing"), [(W, VARIANTS, "missing_category", 1)], []),
    "variants answer changed": (
        change(VARIANTS, 0, answer_changed=True), [(W, VARIANTS, "answer_changed", 1)], []),
    # run_manifest.json
    "claimed accuracy 70": (
        lambda rows: rows[MANIFEST].update(claimed_accuracy=70),
        [(E, MANIFEST, "bad_claimed_accuracy", 1)], ["write 0.7, not 70"]),
    "claimed accuracy text": (
        lambda rows: rows[MANIFEST].update(claimed_accuracy="0.7"),
        [(E, MANIFEST, "bad_claimed_accuracy", 1)], ['"0.7"']),
    **{f"manifest without {field}": (
        lambda rows, field=field: rows[MANIFEST].pop(field), [(W, MANIFEST, f"missing_{field}", 1)], [])
       for field in ("model", "benchmark")},
}


@pytest.mark.parametrize("name", FAULTS)
def test_single_fault(rows, tmp_path, name):
    fault, expected, texts = FAULTS[name]
    fault(rows)
    write_run(tmp_path, rows)
    problems, text = check(tmp_path)
    assert facts(problems) == sorted(expected)
    for problem in problems:
        assert problem.owner == OWNER[problem.file]
        assert f"== {problem.file} ({problem.owner}) ==" in text
        assert f"{problem.severity} {problem.file}: {problem.message}" in text
    if expected:
        [message] = [p.message for p in problems if (p.file, p.code) == expected[0][1:3]]
        assert all(part in message for part in texts), message
    assert_verdict_is_true(tmp_path, problems, text)


def test_good_run_has_no_problems(rows, tmp_path):
    write_run(tmp_path, rows)
    problems, text = check(tmp_path)
    assert problems == []
    assert text.count("No problems found") == 6  # five files and the cross-file checks


def test_sample_folder(tmp_path, capsys):
    make_sample(["--items", "200", "--out-dir", str(tmp_path)])
    capsys.readouterr()
    assert main(["--run-dir", str(tmp_path), "--strict"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1] == "0 errors, 0 warnings. Module 4 can build the report: YES."
    assert lines.count("No problems found") == 5


@pytest.mark.parametrize("name", [RECORDS, VALIDATED, ITEMS, VARIANTS, "handcheck.jsonl"])
def test_every_bad_line_is_reported(rows, tmp_path, name):
    write_run(tmp_path, rows)
    (tmp_path / MANIFEST).unlink()
    (tmp_path / "handcheck.jsonl").write_text('{"a": 1}\n', encoding="utf-8")
    with (tmp_path / name).open("ab") as handle:
        handle.write(b'{oops\n\n[1, 2]\n{"a": "\xff"}\n' + b"nope\n" * 5)
    problems, text = check(tmp_path)
    assert facts(problems) == [(E, name, "invalid_json", 7), (E, name, "not_object", 1)]
    invalid = next(p for p in problems if p.code == "invalid_json")
    n = len((tmp_path / name).read_bytes().splitlines())
    assert invalid.example_lines == (n - 8, n - 5, n - 4, n - 3, n - 2)
    assert_verdict_is_true(tmp_path, problems, text)


def test_several_kinds_of_wrong_correct(rows, tmp_path):
    for index, value in ((3, "true"), (5, "true"), (6, "false"), (7, 0)):
        rows[RECORDS][index]["correct"] = value
    write_run(tmp_path, rows)
    problems, _ = check(tmp_path)
    assert [(p.code, p.count) for p in problems] == [("bad_correct", 2), ("bad_correct", 1), ("bad_correct", 1)]
    assert "Use true without quotes. First lines: 4, 6." in problems[0].message
    assert "Use false without quotes. First lines: 7." in problems[1].message


def test_strange_values_never_crash_the_checker(rows, tmp_path):
    strange = [None, True, 1.5, "", "x", [], {}, [1], {"a": []}, float("nan")]
    for name in (RECORDS, VALIDATED, ITEMS, VARIANTS):
        base = rows[name][-1]
        rows[name] += [{**base, field: value} for field in base for value in strange]
    rows[RECORDS] += [{**rows[RECORDS][0], field: value} for field in base for value in strange]
    write_run(tmp_path, rows)
    problems, text = check(tmp_path)
    assert problems and text.endswith("Module 4 can build the report: NO.")
    for value in (*strange, 10**30, -1):
        (tmp_path / MANIFEST).write_text(
            json.dumps({"claimed_accuracy": value, "files": value, "model": value}), encoding="utf-8")
        check(tmp_path)
        (tmp_path / MANIFEST).write_text(json.dumps(value), encoding="utf-8")
        check(tmp_path)


def test_bom_and_windows_line_ends_are_tolerated(rows, tmp_path):
    write_run(tmp_path, rows)
    (tmp_path / MANIFEST).unlink()
    for name in (RECORDS, VALIDATED, ITEMS, VARIANTS):
        content = (tmp_path / name).read_bytes().replace(b"\n", b"\r\n")
        (tmp_path / name).write_bytes(b"\xef\xbb\xbf" + content)
    (tmp_path / "validator_summary.json").write_bytes(b'\xef\xbb\xbf{"a": 1}')
    assert check(tmp_path)[0] == []


def test_utf16_is_explained_once(rows, tmp_path):
    write_run(tmp_path, rows)
    (tmp_path / MANIFEST).unlink()
    text = (tmp_path / RECORDS).read_text(encoding="utf-8")
    (tmp_path / RECORDS).write_text(text, encoding="utf-16")
    problems, text = check(tmp_path)
    assert facts(problems) == [(E, RECORDS, "wrong_encoding", 1)]
    assert "UTF-16" in text and text.endswith("NO.")


def test_empty_files(tmp_path):
    for name in (RECORDS, VALIDATED):
        (tmp_path / name).touch()
    problems, text = check(tmp_path)
    # Module 4 stops on an empty records or validated file, so these are errors.
    assert facts(problems) == [(E, RECORDS, "empty_file", 1), (E, VALIDATED, "empty_file", 1),
                               (W, VALIDATED, "no_controls", 1), (W, VALIDATED, "none_passed", 1)]
    assert text.endswith("NO.")
    assert_verdict_is_true(tmp_path, problems, text)


@pytest.mark.parametrize("name", [MANIFEST, "validator_summary.json"])
def test_broken_json_file(rows, tmp_path, name):
    write_run(tmp_path, rows)
    (tmp_path / name).write_text('{\n"a": 1\n"b": 2}', encoding="utf-8")
    problems, text = check(tmp_path)
    assert facts(problems) == [(E, name, "invalid_json", 1)]
    assert problems[0].example_lines == (3,) and problems[0].owner == OWNER[name]
    assert text.endswith("NO.")


def test_summary_and_handcheck_content_is_free(rows, tmp_path):
    write_run(tmp_path, rows)
    (tmp_path / "validator_summary.json").write_text("null", encoding="utf-8")
    (tmp_path / "handcheck.jsonl").write_text('{"anything": 1}\n', encoding="utf-8")
    assert check(tmp_path)[0] == []


def edit_files(folder, change_files):
    manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    change_files(manifest)
    (folder / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")


def test_hash_mismatch(rows, tmp_path):
    write_run(tmp_path, rows)
    with (tmp_path / ITEMS).open("a", encoding="utf-8") as handle:
        handle.write("\n")
    problems, text = check(tmp_path)
    assert facts(problems) == [(E, MANIFEST, "hash_mismatch", 1)]
    assert '"items.jsonl"' in problems[0].message
    # Module 4 still builds, and says in the report that the hash does not match.
    assert text.endswith("1 errors, 0 warnings. Module 4 can build the report: YES, with caveats.")
    assert_verdict_is_true(tmp_path, problems, text)
    assert main(["--run-dir", str(tmp_path)]) == 1


@pytest.mark.parametrize("change_files, expected", [
    (lambda m: m.pop("files"), "no_hashes"),
    (lambda m: m.update(files={}), "no_hashes"),
    (lambda m: m["files"].update({RECORDS: "abc"}), "unusable_hash"),
    (lambda m: m["files"].update({"gone.jsonl": "0" * 64}), "named_file_missing"),
])
def test_manifest_hash_warnings(rows, tmp_path, change_files, expected):
    write_run(tmp_path, rows)
    edit_files(tmp_path, change_files)
    assert facts(check(tmp_path)[0]) == [(W, MANIFEST, expected, 1)]


# --- the Module 2 fixture ---------------------------------------------------


def test_module2_fixture_with_named_strengths():
    problems = check_run({VARIANTS: FIXTURE})
    assert facts(problems) == [(W, VARIANTS, "stress_test_control", 3)]


def test_module2_fixture_with_numeric_strengths(tmp_path):
    rows = read_jsonl(FIXTURE)
    for row in rows:
        row.update(strength={"low": 0.05, "medium": 0.1, "high": 1.0}[row["strength"]], family="safe")
        del row["category"]
    write_rows(tmp_path / VARIANTS, rows)
    assert check_run({VARIANTS: tmp_path / VARIANTS}) == []


# --- the command line -------------------------------------------------------


def test_missing_paths_exit_2(tmp_path, capsys):
    assert main(["--records", str(tmp_path / "no.jsonl"), "--items", str(tmp_path / "nor.jsonl")]) == 2
    error = capsys.readouterr().err
    assert "no.jsonl" in error and "nor.jsonl" in error
    assert main(["--run-dir", str(tmp_path / "nowhere")]) == 2
    assert main(["--run-dir", str(tmp_path)]) == 2  # exists, but holds nothing to check
    with pytest.raises(SystemExit) as stopped:
        main([])
    assert stopped.value.code == 2


def test_strict_fails_on_warnings(rows, tmp_path, capsys):
    del rows[RECORDS][0]["failure_type"]
    write_run(tmp_path, rows)
    assert main(["--run-dir", str(tmp_path)]) == 0
    assert capsys.readouterr().out.endswith(
        "0 errors, 1 warnings. Module 4 can build the report: YES, with caveats.\n")
    assert main(["--run-dir", str(tmp_path), "--strict"]) == 1


def test_errors_come_before_warnings(rows, tmp_path):
    del rows[RECORDS][0]["failure_type"]
    rows[RECORDS][1]["correct"] = 1
    write_run(tmp_path, rows)
    assert [p.severity for p in check(tmp_path)[0]] == [E, W]


def test_explicit_file_overrides_run_dir(rows, tmp_path, capsys):
    write_run(tmp_path / "run", rows)
    rows[VALIDATED][0]["validator_status"] = "pass"
    write_rows(tmp_path / "mine.jsonl", rows[VALIDATED])
    assert main(["--run-dir", str(tmp_path / "run")]) == 0
    assert main(["--run-dir", str(tmp_path / "run"), "--validated", str(tmp_path / "mine.jsonl")]) == 1
    assert "ERROR validated.jsonl" in capsys.readouterr().out


@pytest.mark.parametrize("given, last_line", [
    ([RECORDS], "0 errors, 0 warnings in the files checked. Not checked: items.jsonl, variants.jsonl, "
                "validated.jsonl, validator_summary.json, handcheck.jsonl, run_manifest.json."),
    ([VALIDATED], "0 errors, 0 warnings in the files checked. Not checked: records.jsonl, items.jsonl, "
                  "variants.jsonl, validator_summary.json, handcheck.jsonl, run_manifest.json."),
    ([VARIANTS], "0 errors, 0 warnings in the files checked. Not checked: records.jsonl, items.jsonl, "
                 "validated.jsonl, validator_summary.json, handcheck.jsonl, run_manifest.json."),
    ([RECORDS, VALIDATED, VARIANTS], "0 errors, 0 warnings. Module 4 can build the report: YES."),
    ([RECORDS, VALIDATED, ITEMS, VARIANTS, MANIFEST],
     "0 errors, 0 warnings. Module 4 can build the report: YES."),
])
def test_final_line_depends_on_the_files_given(rows, tmp_path, capsys, given, last_line):
    write_run(tmp_path, rows)
    flags = {RECORDS: "--records", VALIDATED: "--validated", ITEMS: "--items", VARIANTS: "--variants",
             MANIFEST: "--manifest"}
    assert main([part for name in given for part in (flags[name], str(tmp_path / name))]) == 0
    output = capsys.readouterr().out
    assert output.splitlines()[-1] == last_line
    assert ("Module 4 can build" in output) is (RECORDS in given and VALIDATED in given)


def test_partial_check_keeps_the_exit_codes(rows, tmp_path, capsys):
    path = tmp_path / RECORDS
    del rows[RECORDS][0]["failure_type"]
    write_rows(path, rows[RECORDS])
    assert main(["--records", str(path)]) == 0
    assert main(["--records", str(path), "--strict"]) == 1
    rows[RECORDS][1]["correct"] = 1
    write_rows(path, rows[RECORDS])
    capsys.readouterr()
    assert main(["--run-dir", str(tmp_path)]) == 1  # found in a folder, with the others missing
    last_line = capsys.readouterr().out.splitlines()[-1]
    assert last_line.startswith("1 errors, 1 warnings in the files checked. Not checked: items.jsonl,")


def test_script_output_is_deterministic(rows, tmp_path):
    """As a real script, with different hash seeds, from another folder."""
    for index in range(0, 20, 3):
        rows[RECORDS][index].update(correct="true", model=f"m{index}")
        rows[VALIDATED][index]["validator_status"] = f"pass{index}"
        rows[RECORDS][T + index]["variant_id"] = f"unknown-٣-{index}"
    write_run(tmp_path, rows)
    outputs = []
    for seed in ("1", "2"):
        shutil.copytree(tmp_path, tmp_path.parent / f"{tmp_path.name}-{seed}")
        done = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "check_files.py"), "--run-dir", "."],
            cwd=tmp_path.parent / f"{tmp_path.name}-{seed}", capture_output=True, check=False,
            env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONIOENCODING": "ascii"})
        assert (done.returncode, done.stderr) == (1, b"")
        outputs.append(done.stdout)
    assert outputs[0] == outputs[1]


def test_speed(tmp_path):
    make_sample(["--items", "2000", "--out-dir", str(tmp_path)])
    start = time.perf_counter()
    assert main(["--run-dir", str(tmp_path)]) == 0
    assert time.perf_counter() - start < 10

import json
import shutil

import pytest

from tools.make_sample_records import main as make_sample
from twisttest.analysis.io import read_jsonl
from twisttest.analysis.stats import analyze
from twisttest.report.build import build_report, main

TOP_LEVEL = {"claim", "reproduced", "twists", "controls", "noise", "examples", "validator", "run_info"}
ALWAYS = ("Twists labelled inside the noise or not clearly real should not be read as proof the "
          "model is robust.")


def build(folder, out, *extra):
    main(["--records", str(folder / "records.jsonl"), "--validated", str(folder / "validated.jsonl"),
          "--out", str(out), *map(str, extra)])
    return load(out)


def load(out):
    def refuse(constant):
        raise AssertionError(f"{constant} in report.json")

    text = (out / "report.json").read_text(encoding="utf-8")
    return json.loads(text, parse_constant=refuse)


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    folder = tmp_path_factory.mktemp("sample")
    make_sample(["--items", "2000", "--out-dir", str(folder)])
    return folder


@pytest.fixture(scope="module")
def report(sample):
    return build(sample, sample)


def small(folder, *extra):
    make_sample(["--items", "40", "--out-dir", str(folder), *extra])
    return folder


def test_report_matches_analyze(sample, report):
    assert set(report) == TOP_LEVEL
    expected = analyze(read_jsonl(sample / "records.jsonl"), read_jsonl(sample / "validated.jsonl"))
    reported = report["twists"] + report["controls"]
    assert len(reported) == len(expected) == 6
    assert [r["control"] for r in reported] == [False] * 5 + [True]
    for got, want in zip(reported, expected):
        assert got.pop("label") and got.pop("reason")
        assert got == json.loads(json.dumps(want))


def test_building_twice_is_byte_identical(sample, report, tmp_path):
    build(sample, tmp_path)
    content = (tmp_path / "report.json").read_bytes()
    assert content == (sample / "report.json").read_bytes()
    assert b"\r" not in content


def test_build_report_returns_what_is_written(sample, report):
    built = build_report(sample / "records.jsonl", sample / "validated.jsonl")
    assert built == load(sample)


def test_claim_and_reproduced(sample, report):
    originals = [r for r in read_jsonl(sample / "records.jsonl") if r["kind"] == "original"]
    scored = [r["correct"] for r in originals if r["correct"] is not None]
    reproduced = report["reproduced"]
    assert reproduced["n"] == len(scored)
    assert reproduced["accuracy"] == sum(scored) / len(scored)
    assert reproduced["ci"][0] < reproduced["accuracy"] < reproduced["ci"][1]
    assert set(reproduced["per_run"]) == {"1", "2", "3"}
    assert report["claim"] == {"claimed_accuracy": 0.70, "source": "run_manifest.json",
                               "difference_vs_reproduced": reproduced["accuracy"] - 0.70}


def test_run_info_and_limitations(report):
    info = report["run_info"]
    assert info["models"] == ["sample-model"]
    assert (info["n_items"], info["n_original_runs"], info["n_twisted_runs"]) == (2000, 3, 1)
    rows = report["twists"] + report["controls"]
    assert info["dropped"] == {
        "excluded_null": sum(r["n_excluded_null"] for r in rows), "unmatched": 0,
        "not_passed": sum(r["n_skipped_not_passed"] for r in rows), "unknown_variant": 0}
    counts = report["validator"]["status_counts"]
    assert list(counts) == ["passed", "flagged", "rejected", "unverified"]
    assert sum(counts.values()) == 12000
    assert counts["flagged"] + counts["rejected"] == info["dropped"]["not_passed"]
    assert info["is_sample"] is True
    assert info["limitations"] == ["Noise was measured on original questions only.",
                                   "SAMPLE DATA, NOT A REAL RESULT.", ALWAYS]


def test_optional_files_missing(sample, tmp_path, capsys):
    for name in ("records.jsonl", "validated.jsonl"):
        shutil.copy(sample / name, tmp_path / name)
    report = build(tmp_path, tmp_path, "--handcheck", tmp_path / "nope.jsonl")
    assert "nope.jsonl not found" in capsys.readouterr().err
    assert report["claim"] == {"claimed_accuracy": None, "source": None,
                               "difference_vs_reproduced": None}
    assert report["validator"]["summary"] is None
    assert report["validator"]["handcheck_rows"] is None
    assert len(report["examples"]["examples"]) == 5
    assert all(e["original_question"] is None for e in report["examples"]["examples"])
    assert report["run_info"]["is_sample"] is False


def test_optional_files_given(tmp_path):
    small(tmp_path)
    summary, handcheck = tmp_path / "summary.json", tmp_path / "handcheck.jsonl"
    summary.write_text('{"agreement": 0.9, "undefined": NaN}', encoding="utf-8")
    handcheck.write_text('{"a": 1}\n{"a": 2}\n', encoding="utf-8")
    report = build(tmp_path, tmp_path, "--validator-summary", summary, "--handcheck", handcheck)
    assert report["validator"]["summary"] == {"agreement": 0.9, "undefined": None}
    assert report["validator"]["handcheck_rows"] == 2


def test_one_original_run(tmp_path):
    report = build(small(tmp_path, "--runs", "1"), tmp_path)
    assert report["noise"]["available"] is False and report["noise"]["floor"] is None
    limitations = report["run_info"]["limitations"]
    assert "Noise floor unavailable: only one original run." in limitations
    assert "Noise was measured on original questions only." not in limitations


def test_several_twisted_runs_are_disclosed(tmp_path):
    report = build(small(tmp_path, "--twisted-runs", "2"), tmp_path)
    assert any(text.startswith("Several twisted runs:") for text in report["run_info"]["limitations"])


def test_empty_input(tmp_path):
    for name in ("records.jsonl", "validated.jsonl"):
        (tmp_path / name).touch()
    report = build(tmp_path, tmp_path / "new" / "folder")
    assert set(report) == TOP_LEVEL
    assert report["twists"] == report["controls"] == []
    assert report["reproduced"]["accuracy"] is None and report["reproduced"]["ci"] is None
    assert report["examples"] == {"group": None, "examples": []}
    assert report["run_info"]["limitations"] == [
        "Noise floor unavailable: no original runs.",
        "No run manifest found: input files were not verified as belonging to one run.", ALWAYS]


def test_no_twisted_records(tmp_path):
    report = build(small(tmp_path, "--twisted-runs", "0"), tmp_path)
    assert all(row["n_pairs"] == 0 and row["drop"] is None for row in report["twists"])
    assert report["examples"] == {"group": None, "examples": []}


@pytest.mark.parametrize("missing", ["records.jsonl", "validated.jsonl"])
def test_missing_required_file_is_named(tmp_path, capsys, missing):
    small(tmp_path)
    (tmp_path / missing).unlink()
    with pytest.raises(SystemExit):
        build(tmp_path, tmp_path)
    assert missing in capsys.readouterr().err


@pytest.mark.parametrize("content", ['{"claimed_accuracy": 70}', '{"claimed_accuracy": NaN}', "[]", "{oops"])
def test_bad_manifest_is_named(tmp_path, capsys, content):
    small(tmp_path)
    (tmp_path / "run_manifest.json").write_text(content, encoding="utf-8")
    with pytest.raises(SystemExit):
        build(tmp_path, tmp_path)
    assert "run_manifest.json" in capsys.readouterr().err

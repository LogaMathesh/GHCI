import json

import pytest

from tools.make_sample_records import main as make_sample
from twisttest.report.build import main

NO_MANIFEST = "No run manifest found: input files were not verified as belonging to one run."
HASHED = ["records.jsonl", "validated.jsonl", "items.jsonl"]


@pytest.fixture
def run_dir(tmp_path):
    folder = tmp_path / "run"
    make_sample(["--items", "40", "--out-dir", str(folder)])
    return folder


def build(folder, *extra):
    main(["--run-dir", str(folder), *map(str, extra)])
    return info(folder)


def info(folder):
    return json.loads((folder / "report.json").read_text(encoding="utf-8"))["run_info"]


def append_blank_line(path):
    """Changes the hash but not the content."""
    path.write_bytes(path.read_bytes() + b"\n")


def edit_manifest(folder, change):
    path = folder / "run_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    change(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_run_dir_equals_explicit_paths(run_dir, tmp_path):
    build(run_dir)
    main(["--records", str(run_dir / "records.jsonl"), "--validated", str(run_dir / "validated.jsonl"),
          "--out", str(tmp_path / "explicit")])
    explicit = (tmp_path / "explicit" / "report.json").read_bytes()
    assert (run_dir / "report.json").read_bytes() == explicit


def test_run_dir_finds_module_3_files_and_out_overrides(run_dir, tmp_path):
    (run_dir / "validator_summary.json").write_text('{"agreement": 0.9}', encoding="utf-8")
    (run_dir / "handcheck.jsonl").write_text('{"a": 1}\n', encoding="utf-8")
    main(["--run-dir", str(run_dir), "--out", str(tmp_path / "out")])
    assert not (run_dir / "report.json").exists()
    report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert report["validator"]["summary"] == {"agreement": 0.9}
    assert report["validator"]["handcheck_rows"] == 1
    assert report["run_info"]["manifest_check"]["unverified"] == ["validator_summary.json", "handcheck.jsonl"]
    assert ("No hash recorded for validator_summary.json, handcheck.jsonl: not verified."
            in report["run_info"]["limitations"])


def test_explicit_file_overrides_run_dir_and_is_the_one_checked(run_dir, tmp_path):
    other = tmp_path / "other"
    make_sample(["--items", "30", "--seed", "7", "--out-dir", str(other)])
    result = build(run_dir, "--records", other / "records.jsonl", "--validated", other / "validated.jsonl")
    assert result["n_items"] == 30
    assert result["manifest_check"]["mismatched"] == ["records.jsonl", "validated.jsonl"]
    assert result["manifest_check"]["checked"] == ["items.jsonl"]


def test_matching_hashes(run_dir):
    result = build(run_dir, "--strict")
    assert result["run_id"] == "sample"
    assert result["manifest_check"] == {
        "checked": HASHED, "mismatched": [], "unverified": [], "manifest_found": True}
    assert not any("hash" in text.lower() for text in result["limitations"])


def test_modified_file_is_reported(run_dir):
    append_blank_line(run_dir / "validated.jsonl")
    result = build(run_dir)
    assert result["manifest_check"]["mismatched"] == ["validated.jsonl"]
    assert result["manifest_check"]["checked"] == ["records.jsonl", "items.jsonl"]
    assert ("Hash mismatch for validated.jsonl: these files may come from different runs."
            in result["limitations"])


def test_missing_manifest(run_dir):
    (run_dir / "run_manifest.json").unlink()
    result = build(run_dir)
    assert result["run_id"] is None
    assert result["manifest_check"] == {
        "checked": [], "mismatched": [], "unverified": HASHED, "manifest_found": False}
    assert NO_MANIFEST in result["limitations"]


def test_hash_prefixes(run_dir):
    def shorten(manifest):
        files = manifest["files"]
        files["records.jsonl"] = files["records.jsonl"][:12].upper()
        files["validated.jsonl"] = files["validated.jsonl"][:11]  # too short to trust
        files["items.jsonl"] = "0" * 12

    edit_manifest(run_dir, shorten)
    assert build(run_dir)["manifest_check"] == {
        "checked": ["records.jsonl"], "mismatched": ["items.jsonl"],
        "unverified": ["validated.jsonl"], "manifest_found": True}


@pytest.mark.parametrize("files", [None, [], {"records.jsonl": 5}])
def test_manifest_without_usable_hashes(run_dir, files):
    edit_manifest(run_dir, lambda manifest: manifest.update(files=files))
    assert build(run_dir)["manifest_check"]["unverified"] == HASHED


@pytest.mark.parametrize("problem", ["mismatch", "no manifest"])
def test_strict_fails_after_writing(run_dir, problem):
    if problem == "mismatch":
        append_blank_line(run_dir / "records.jsonl")
    else:
        (run_dir / "run_manifest.json").unlink()
    with pytest.raises(SystemExit) as stopped:
        build(run_dir, "--strict")
    assert stopped.value.code not in (0, None)
    assert info(run_dir)["manifest_check"]["manifest_found"] is (problem == "mismatch")


@pytest.mark.parametrize("missing", ["records.jsonl", "validated.jsonl"])
def test_missing_required_file_names_the_path(run_dir, capsys, missing):
    (run_dir / missing).unlink()
    with pytest.raises(SystemExit):
        build(run_dir)
    assert str(run_dir / missing) in capsys.readouterr().err


def test_run_dir_or_explicit_paths_are_needed(run_dir, capsys):
    with pytest.raises(SystemExit):
        main(["--records", str(run_dir / "records.jsonl")])
    assert "--run-dir" in capsys.readouterr().err

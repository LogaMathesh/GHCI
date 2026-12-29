"""run_all: argument checks, and a smoke test of the whole pipeline against the
stub model server (tools/stub_model_server.py) on port 8089. No real model."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pytest

from twisttest.run_all import RUN_ID, main, make_run_id, valid_run_id

ROOT = Path(__file__).resolve().parents[1]
PORT = 8089
STUB = f"http://127.0.0.1:{PORT}/v1"


def write_items(path: Path, n: int = 5) -> Path:
    rows = [json.loads(line) for line in (ROOT / "data" / "items.jsonl").read_text(encoding="utf-8").splitlines()[:n]]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


# --- arguments -------------------------------------------------------------------------------

def test_generated_run_id_matches_module4_rule():
    run_id = make_run_id("qwen/2.5 0.5B:Q4", 42, datetime(2026, 12, 9, 15, 30, tzinfo=timezone.utc))
    assert run_id == "20261209T153000Z-qwen-2.5-0.5B-Q4-s42"
    assert RUN_ID.fullmatch(run_id) and valid_run_id(run_id)


@pytest.mark.parametrize("extra, message", [
    (["--twisted-runs", "4"], "--twisted-runs cannot exceed --originals-runs"),
    (["--claimed-accuracy", "80"], "fraction from 0 to 1"),
    (["--validator-model", "v"], "give both --validator-address and --validator-model"),
    (["--run-id", "../escape"], "--run-id may use only"),
])
def test_bad_arguments_stop_before_anything_runs(tmp_path, capsys, extra, message):
    items = write_items(tmp_path / "items.jsonl")
    with pytest.raises(SystemExit) as stop:
        main(["--items", str(items), "--twists", "spacing", "--model", "m", "--address", STUB,
              "--out-root", str(tmp_path / "runs"), *extra])
    assert stop.value.code == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_existing_run_folder_is_not_overwritten(tmp_path, capsys):
    items = write_items(tmp_path / "items.jsonl")
    (tmp_path / "runs" / "r1").mkdir(parents=True)
    (tmp_path / "runs" / "r1" / "records.jsonl").write_text("{}\n", encoding="utf-8")
    code = main(["--items", str(items), "--twists", "spacing", "--model", "m", "--address", STUB,
                 "--out-root", str(tmp_path / "runs"), "--run-id", "r1"])
    assert code == 2
    assert "already exists" in capsys.readouterr().err


def test_first_failed_stage_is_named(tmp_path, capsys):
    # An unknown twist makes generate fail: later stages must not run.
    items = write_items(tmp_path / "items.jsonl")
    code = main(["--items", str(items), "--twists", "no_such_twist", "--model", "m", "--address", STUB,
                 "--out-root", str(tmp_path / "runs"), "--run-id", "bad"])
    assert code == 1
    err = capsys.readouterr().err
    assert "FAILED at stage 'generate variants (Module 2)'" in err
    assert "Unknown twist" in err
    assert not (tmp_path / "runs" / "bad" / "validated.jsonl").exists()


# --- smoke test with the stub model server ---------------------------------------------------------

@pytest.fixture(scope="module")
def stub_server():
    process = subprocess.Popen([sys.executable, str(ROOT / "tools" / "stub_model_server.py"), "--port", str(PORT)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        for _ in range(100):
            if process.poll() is not None:
                pytest.skip(f"stub model server could not start on port {PORT}: "
                            f"{process.stderr.read().decode(errors='replace')[-300:]}")
            try:
                urllib.request.urlopen(f"{STUB}/models", timeout=1).read()
                break
            except OSError:
                time.sleep(0.1)
        else:
            pytest.skip(f"stub model server did not answer on port {PORT}")
        yield STUB
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_smoke_whole_pipeline(stub_server, tmp_path):
    items = write_items(tmp_path / "items.jsonl", 5)
    out_root = tmp_path / "runs"
    result = subprocess.run(
        [sys.executable, "-m", "twisttest.run_all", "--items", str(items),
         "--twists", "typos:0.05,0.10", "digits_as_words", "arabic_digits", "rename_person", "spacing", "casing",
         "--seed", "42", "--model", "stub-model", "--address", stub_server,
         "--originals-runs", "3", "--twisted-runs", "1", "--claimed-accuracy", "0.9",
         "--validator-address", stub_server, "--validator-model", "stub-validator",
         "--skip-model-checks-for-safe", "--run-id", "smoke", "--out-root", str(out_root)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    run = out_root / "smoke"
    for name in ("items.jsonl", "variants.jsonl", "validated.jsonl", "validator_summary.json",
                 "records.jsonl", "run_manifest.json", "report.json", "report.html"):
        assert (run / name).is_file(), name

    # Stages ran in order, and the checker passed.
    out = result.stdout
    stages = ["generate variants", "validate", "run originals", "run twisted", "write run_manifest.json",
              "build report", "check files"]
    positions = [out.index(f"=== {stage}") for stage in stages]
    assert positions == sorted(positions)
    assert "0 errors" in out and "Module 4 can build the report: YES" in out

    # Records: 5 items x 3 original runs, plus each passed variant once.
    records = [json.loads(line) for line in (run / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    validated = [json.loads(line) for line in (run / "validated.jsonl").read_text(encoding="utf-8").splitlines()]
    passed = [v for v in validated if v["validator_status"] == "passed"]
    assert sum(r["kind"] == "original" for r in records) == 15
    assert sum(r["kind"] == "twisted" for r in records) == len(passed) > 0
    assert {r["run"] for r in records if r["kind"] == "twisted"} == {1}

    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_id"] == "smoke"
    assert manifest["model"] == "stub-model" and manifest["benchmark"] == "gsm8k"
    assert manifest["claimed_accuracy"] == 0.9
    assert (manifest["originals_runs"], manifest["twisted_runs"]) == (3, 1)
    assert set(manifest["files"]) == {"items.jsonl", "variants.jsonl", "validated.jsonl",
                                      "records.jsonl", "validator_summary.json"}

    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    assert report["run_info"]["run_id"] == "smoke"
    check = report["run_info"]["manifest_check"]
    assert check["mismatched"] == [] and check["manifest_found"] is True
    assert report["claim"]["claimed_accuracy"] == 0.9
    assert report["controls"] and report["twists"]


# --- the --key value is never printed -------------------------------------------------------

FAKE_KEY = "sk-FAKE-do-not-print-7f3a9"


class EchoingPopen:
    """Stands in for subprocess.Popen: records the command and prints it back,
    the way a careless stage might. ``fail_on`` makes that stage exit with code 1."""

    commands: list[list[str]] = []
    fail_on: str | None = None

    def __init__(self, command, **kwargs):
        EchoingPopen.commands.append(list(command))
        self.command = command
        self.stdout = iter([f"stage got: {' '.join(command)}\n", "done\n"])

    def wait(self):
        return 1 if self.fail_on and self.fail_on in self.command else 0


def run_with_key(tmp_path, monkeypatch, fail_on=None):
    import twisttest.run_all as run_all

    EchoingPopen.commands = []
    EchoingPopen.fail_on = fail_on
    monkeypatch.setattr(run_all.subprocess, "Popen", EchoingPopen)
    items = write_items(tmp_path / "items.jsonl", 2)
    return main(["--items", str(items), "--twists", "spacing", "--model", "m", "--address", STUB,
                 "--key", FAKE_KEY, "--out-root", str(tmp_path / "runs"), "--run-id", "keyed"])


def test_key_is_masked_in_printed_commands_and_manifest(tmp_path, monkeypatch, capsys):
    assert run_with_key(tmp_path, monkeypatch) == 0
    out, err = capsys.readouterr()
    assert FAKE_KEY not in out and FAKE_KEY not in err
    assert "--key ***" in out
    # The real key still goes to the model stages.
    runner_commands = [c for c in EchoingPopen.commands if "twisttest.runner.run" in c]
    assert len(runner_commands) == 2
    assert all(c[c.index("--key") + 1] == FAKE_KEY for c in runner_commands)
    manifest = (tmp_path / "runs" / "keyed" / "run_manifest.json").read_text(encoding="utf-8")
    assert FAKE_KEY not in manifest and "--key ***" in manifest


def test_key_is_masked_in_failure_message(tmp_path, monkeypatch, capsys):
    assert run_with_key(tmp_path, monkeypatch, fail_on="twisttest.runner.run") == 1
    out, err = capsys.readouterr()
    assert "FAILED at stage 'run originals (Module 1)'" in err
    assert FAKE_KEY not in out and FAKE_KEY not in err
    assert "***" in err


def test_mask_command_forms():
    from twisttest.run_all import mask_command

    assert mask_command(["a", "--key", "s", "--model", "m"]) == ["a", "--key", "***", "--model", "m"]
    assert mask_command(["--key=s", "x"]) == ["--key=***", "x"]
    assert mask_command(["--model", "m"]) == ["--model", "m"]


# --- prompt version -------------------------------------------------------------------------

PROMPTS = ROOT / "twisttest" / "prompts"


def run_with_prompt(tmp_path, monkeypatch, extra):
    import twisttest.run_all as run_all

    EchoingPopen.commands = []
    EchoingPopen.fail_on = None
    monkeypatch.setattr(run_all.subprocess, "Popen", EchoingPopen)
    items = write_items(tmp_path / "items.jsonl", 2)
    code = main(["--items", str(items), "--twists", "spacing", "--model", "m", "--address", STUB,
                 "--out-root", str(tmp_path / "runs"), "--run-id", "prompted", *extra])
    manifest = json.loads((tmp_path / "runs" / "prompted" / "run_manifest.json").read_text(encoding="utf-8"))
    runner_commands = [c for c in EchoingPopen.commands if "twisttest.runner.run" in c]
    return code, manifest, [Path(c[c.index("--prompt") + 1]) for c in runner_commands]


def test_v2_prompt_is_the_default_and_recorded_in_the_manifest(tmp_path, monkeypatch):
    import hashlib

    code, manifest, prompts = run_with_prompt(tmp_path, monkeypatch, [])
    v2 = PROMPTS / "gsm8k_v2.txt"
    assert code == 0
    assert manifest["prompt"] == "twisttest/prompts/gsm8k_v2.txt"
    assert manifest["prompt_sha256"] == hashlib.sha256(v2.read_bytes()).hexdigest()
    assert prompts == [v2, v2]


def test_v1_prompt_is_selectable(tmp_path, monkeypatch):
    import hashlib

    v1 = PROMPTS / "gsm8k_v1.txt"
    code, manifest, prompts = run_with_prompt(tmp_path, monkeypatch, ["--prompt", str(v1)])
    assert code == 0
    assert manifest["prompt"] == "twisttest/prompts/gsm8k_v1.txt"
    assert manifest["prompt_sha256"] == hashlib.sha256(v1.read_bytes()).hexdigest()
    assert prompts == [v1, v1]


def test_exact_mode_uses_the_short_answer_prompt(tmp_path, monkeypatch):
    from twisttest.runner.run import PROMPTS as RUNNER_PROMPTS

    short = PROMPTS / "short_answer_v1.txt"
    code, manifest, prompts = run_with_prompt(tmp_path, monkeypatch, ["--answer-mode", "exact"])
    assert code == 0
    assert manifest["prompt"] == "twisttest/prompts/short_answer_v1.txt"
    assert prompts == [short, short]
    assert RUNNER_PROMPTS["exact"] == short
    text = short.read_text(encoding="utf-8")
    assert "{question}" in text and "Answer: <answer>" in text
    assert "math" not in text.lower() and "number" not in text.lower()


def test_a_key_from_the_environment_is_not_put_in_any_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    code, _, _ = run_with_prompt(tmp_path, monkeypatch, [])
    out, err = capsys.readouterr()
    assert code == 0
    assert all(FAKE_KEY not in " ".join(command) for command in EchoingPopen.commands)
    assert FAKE_KEY not in out + err


def test_missing_prompt_file_is_refused(tmp_path):
    items = write_items(tmp_path / "items.jsonl", 2)
    with pytest.raises(SystemExit):
        main(["--items", str(items), "--twists", "spacing", "--model", "m", "--address", STUB,
              "--prompt", str(tmp_path / "nope.txt"), "--out-root", str(tmp_path / "runs")])


def test_v2_prompt_asks_for_a_bare_number():
    from twisttest.runner.run import DEFAULT_PROMPT

    assert DEFAULT_PROMPT == PROMPTS / "gsm8k_v2.txt"
    text = DEFAULT_PROMPT.read_text(encoding="utf-8")
    assert "{question}" in text and "Answer: <number>" in text
    for word in ("digits", "no words", "no units", "no currency symbols", "no sentence"):
        assert word in text
    assert (PROMPTS / "gsm8k_v1.txt").read_text(encoding="utf-8").count("Answer: <number>") == 1

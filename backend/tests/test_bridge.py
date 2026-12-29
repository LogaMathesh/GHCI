"""Module 1 and Module 2 together, with a stub model and no network."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from twisttest import bridge
from twisttest.runner.run import main as run_main
from twisttest.sources.gsm8k import build_items
from twisttest.twists.generate import main as generate_main

QUESTION = "Janet has 12 apples and eats 5 of them. How many apples remain?"


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_module_1_items_flow_through_module_2_into_the_runner(tmp_path):
    items = tmp_path / "items.jsonl"
    contract = tmp_path / "items.contract.jsonl"
    variants = tmp_path / "variants.jsonl"
    runnable = tmp_path / "validated.module1.jsonl"
    records = tmp_path / "records.jsonl"
    # Built by Module 1's own loader, so a change in its format shows up here.
    bridge.write_jsonl(items, build_items([{"question": QUESTION, "answer": "12-5=7\n#### 7"}]))
    original_bytes = items.read_bytes()

    bridge.main(["items", "--in", str(items), "--out", str(contract)])
    generate_main(["--items", str(contract), "--twist", "arabic_digits",
                   "--twist", "casing", "--out", str(variants)])
    bridge.main(["variants", "--in", str(variants), "--out", str(runnable), "--allow-unchecked"])
    with patch("twisttest.runner.run.ask", return_value="Answer: 7"):
        run_main(["--items", str(items), "--variants", str(runnable),
                  "--address", "http://stub/v1", "--model", "stub", "--runs", "1",
                  "--out", str(records), "--cache-dir", str(tmp_path / "cache")])

    assert items.read_bytes() == original_bytes
    results = read(records)
    assert [r["kind"] for r in results] == ["original", "twisted", "twisted"]
    assert [r["id"] for r in results[1:]] == [v["variant_id"] for v in read(variants)]
    assert all(r["correct"] is True for r in results)


def variant(**extra):
    return {"variant_id": "v1", "item_id": "i1", "family": "safe", "question": "q",
            "answer": "1", **extra}


@pytest.mark.parametrize("status", ["passed", "flagged", "rejected", "unverified"])
def test_validator_status_is_carried_over_unchanged(status):
    row = bridge.runner_variants([variant(validator_status=status, validator_notes="n")])[0]
    assert (row["id"], row["status"], row["validator_notes"]) == ("v1", status, "n")


def test_unchecked_variants_need_an_explicit_flag():
    with pytest.raises(ValueError, match="Module 3"):
        bridge.runner_variants([variant()])
    row = bridge.runner_variants([variant()], allow_unchecked=True)[0]
    assert (row["status"], row["validator_notes"]) == ("passed", bridge.UNCHECKED_NOTE)
    with pytest.raises(ValueError, match="safe-family"):
        bridge.runner_variants([variant(family="llm")], allow_unchecked=True)


def test_trial_files_cover_the_same_questions(tmp_path):
    source = tmp_path / "items.jsonl"
    bridge.write_jsonl(source, [
        {"id": f"gsm8k-test-{n}", "question": QUESTION, "answer": "7"} for n in range(5)
    ])
    bridge.main(["trial", "--in", str(source), "--limit", "2", "--out-dir", str(tmp_path / "t")])
    items, variants = read(tmp_path / "t" / "items.jsonl"), read(tmp_path / "t" / "variants.jsonl")
    assert [i["id"] for i in items] == ["gsm8k-test-0", "gsm8k-test-1"]
    assert {v["item_id"] for v in variants} == {i["id"] for i in items}
    assert all(v["status"] == "passed" and v["family"] == "safe" and v["id"] == v["variant_id"]
               for v in variants)


def test_bridge_refuses_to_overwrite_its_input(tmp_path):
    path = tmp_path / "items.jsonl"
    path.write_text('{"id":"a","question":"q","answer":"1"}\n', encoding="utf-8")
    with pytest.raises(SystemExit):
        bridge.main(["items", "--in", str(path), "--out", str(path)])
    assert path.read_text(encoding="utf-8").startswith('{"id"')

import hashlib
import json
from collections import Counter

import pytest

from tools.make_sample_records import MODEL, NOTE, TWISTS, generate, generate_items, main
from twisttest.analysis.io import read_jsonl
from twisttest.analysis.stats import analyze

RECORD_FIELDS = {"record_id", "item_id", "variant_id", "kind", "model", "run", "model_output",
                 "extracted_answer", "correct", "failure_type"}
VALIDATED_FIELDS = {"variant_id", "item_id", "twist", "family", "strength", "seed", "control",
                    "question", "answer", "answer_changed", "validator_status", "validator_notes"}


@pytest.fixture(scope="module")
def sample():
    return generate()


def test_same_seed_gives_identical_files(tmp_path):
    first, second, other = tmp_path / "first", tmp_path / "second", tmp_path / "other"
    main(["--items", "50", "--seed", "7", "--out-dir", str(first)])
    main(["--items", "50", "--seed", "7", "--out-dir", str(second)])
    main(["--items", "50", "--seed", "8", "--out-dir", str(other)])
    for name in ("records.jsonl", "validated.jsonl", "items.jsonl", "run_manifest.json", "NOTE.txt"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    assert (first / "records.jsonl").read_bytes() != (other / "records.jsonl").read_bytes()
    assert (first / "NOTE.txt").read_text(encoding="utf-8").strip() == NOTE
    # Arabic digits stay readable instead of being escaped.
    assert "\\u" not in (first / "validated.jsonl").read_text(encoding="utf-8")


def test_counts_and_contract_fields():
    records, validated = generate(items=20, runs=3, twisted_runs=2)
    kinds = Counter((r["kind"], r["run"]) for r in records)
    n_variants = 20 * len(TWISTS)
    assert kinds == {("original", 1): 20, ("original", 2): 20, ("original", 3): 20,
                     ("twisted", 1): n_variants, ("twisted", 2): n_variants}
    assert len(validated) == n_variants
    assert all(set(r) == RECORD_FIELDS for r in records)
    assert all(set(v) == VALIDATED_FIELDS for v in validated)


def test_original_accuracy_and_nulls(sample):
    records, _ = sample
    originals = [r for r in records if r["kind"] == "original"]
    scored = [r["correct"] for r in originals if r["correct"] is not None]
    assert 0.55 <= sum(scored) / len(scored) <= 0.75
    for kind in ("original", "twisted"):
        rows = [r for r in records if r["kind"] == kind]
        nulls = [r for r in rows if r["correct"] is None]
        assert 0 < len(nulls) / len(rows) < 0.06
        assert all(r["extracted_answer"] is None for r in nulls)


def test_runs_correlate(sample):
    records, _ = sample
    by_run = {(r["item_id"], r["run"]): r["correct"] for r in records if r["kind"] == "original"}
    second_when_first_wrong = [
        by_run[item, 2] for (item, run), correct in by_run.items()
        if run == 1 and correct is False and by_run[item, 2] is not None
    ]
    # Independent runs would be right about 65% of the time here.
    assert sum(second_when_first_wrong) / len(second_when_first_wrong) < 0.4


def test_status_mix(sample):
    _, validated = sample
    share = Counter(v["validator_status"] for v in validated)
    assert 0.80 <= share["passed"] / len(validated) <= 0.97
    assert 0.01 <= share["flagged"] / len(validated) <= 0.12
    assert 0.01 <= share["rejected"] / len(validated) <= 0.12


def test_items_are_the_questions_that_were_twisted():
    _, validated = generate(items=30, runs=2, seed=7)
    items = {item["item_id"]: item for item in generate_items(items=30, runs=2, seed=7)}
    assert len(items) == 30
    for variant in validated:
        item = items[variant["item_id"]]
        assert item["benchmark"] == "sample"
        assert item["answer"] == variant["answer"]
        if variant["twist"] == "spacing":
            assert variant["question"].replace("  ", " ") == item["question"]


def test_manifest(tmp_path):
    main(["--items", "5", "--runs", "3", "--twisted-runs", "2", "--out-dir", str(tmp_path)])
    assert json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8")) == {
        "model": MODEL, "benchmark": "sample", "claimed_accuracy": 0.70, "prompt": "sample",
        "temperature": 0.0, "originals_runs": 3, "twisted_runs": 2, "run_id": "sample",
        "files": {name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
                  for name in ("records.jsonl", "validated.jsonl", "items.jsonl")}}


def test_more_twisted_runs_than_runs_is_refused():
    with pytest.raises(ValueError, match="twisted-runs"):
        generate(items=5, runs=1, twisted_runs=2)


def test_end_to_end(tmp_path):
    # 200 items is too few: sampling noise puts another twist on top in roughly
    # one seed in nine (seed 42 included). 2000 items makes the order reliable.
    main(["--items", "2000", "--out-dir", str(tmp_path)])
    results = analyze(read_jsonl(tmp_path / "records.jsonl"), read_jsonl(tmp_path / "validated.jsonl"))
    assert len(results) == len(TWISTS)

    largest = max((r for r in results if not r["control"]), key=lambda r: r["drop"])
    assert (largest["twist"], largest["strength"]) == ("typos", "0.20")
    [spacing] = [r for r in results if r["control"]]
    assert spacing["twist"] == "spacing"
    assert largest["drop"] > spacing["drop"]
    assert abs(spacing["drop"]) <= 0.01  # its flip rates balance

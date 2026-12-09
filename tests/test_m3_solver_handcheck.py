"""Module 3: solver check, refusal rule, safe-family flag, validator_summary.json, hand-check.
No network: the validator model is a stub ``ask``."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from twisttest.checks.handcheck import flaw_rates, run_handcheck, sample_for_handcheck
from twisttest.checks.schema import ValidatedVariant, read_jsonl, write_jsonl
from twisttest.checks.solver import Solver
from twisttest.checks.validate import main as validate_main
from twisttest.checks.validate import validate_variants

ORIGINAL = "Sam has 16 eggs and eats 3. How many eggs are left?"


def item(item_id: str = "item-1", question: str = ORIGINAL, answer: str = "13") -> dict:
    return {"item_id": item_id, "benchmark": "gsm8k", "question": question, "answer": answer}


def variant(variant_id: str = "v-1", item_id: str = "item-1", question: str | None = None,
            twist: str = "spacing", family: str = "safe", answer: str = "13") -> dict:
    return {
        "variant_id": variant_id, "item_id": item_id, "twist": twist, "family": family,
        "strength": 1.0, "seed": 42, "control": False,
        "question": question or ORIGINAL.replace("eats 3.", "eats  3."),
        "answer": answer, "answer_changed": False,
    }


def stub_ask(replies: dict[str, str]):
    """Reply by the first marker found in the prompt; the original question is the default."""
    def ask(address, model, prompt, key=None, temperature=0.0):
        for marker, reply in replies.items():
            if marker in prompt:
                return reply
        raise AssertionError(f"unexpected prompt: {prompt!r}")
    return Mock(side_effect=ask)


def make_solver(ask, tmp_path: Path | None = None, model: str = "validator-m") -> Solver:
    return Solver("http://stub/v1", model, model_under_test="model-under-test", ask_fn=ask,
                  cache_dir=tmp_path / "cache" if tmp_path else None)


def run(tmp_path: Path, items: list[dict], variants: list[dict], **kwargs) -> list[dict]:
    write_jsonl(tmp_path / "items.jsonl", items)
    write_jsonl(tmp_path / "variants.jsonl", variants)
    validate_variants(tmp_path / "items.jsonl", tmp_path / "variants.jsonl", tmp_path / "validated.jsonl", **kwargs)
    return read_jsonl(tmp_path / "validated.jsonl")


# --- solver -----------------------------------------------------------------------------

def test_solver_passed_when_both_correct():
    ask = stub_ask({"eats  3.": "Answer: 13", "eats 3.": "Answer: 13"})
    result, original = make_solver(ask).check(ORIGINAL, "13", variant()["question"], "13")
    assert result.status == "passed"
    assert original.correct is True


def test_solver_flags_original_right_variant_wrong():
    ask = stub_ask({"eats  3.": "Answer: 19", "eats 3.": "Answer: 13"})
    result, _ = make_solver(ask).check(ORIGINAL, "13", variant()["question"], "13")
    assert result.status == "flagged"
    assert "solved the original correctly but the variant incorrectly" in result.reason


@pytest.mark.parametrize("reply", ["Answer: 12", "I cannot tell."])
def test_solver_unverified_when_original_not_solved(reply):
    ask = stub_ask({"eats 3.": reply})
    result, original = make_solver(ask).check(ORIGINAL, "13", variant()["question"], "13")
    assert result.status == "unverified"
    assert ask.call_count == 1  # the variant is not asked: no information either way
    assert original.correct is (None if "cannot" in reply else False)


def test_solver_unverified_when_variant_unreadable():
    ask = stub_ask({"eats  3.": "no idea", "eats 3.": "Answer: 13"})
    result, _ = make_solver(ask).check(ORIGINAL, "13", variant()["question"], "13")
    assert result.status == "unverified"


def test_solver_unverified_when_model_unreachable():
    ask = Mock(side_effect=TimeoutError("timed out"))
    result, original = make_solver(ask).check(ORIGINAL, "13", variant()["question"], "13")
    assert result.status == "unverified"
    assert original.error is not None


# --- refusal rule -----------------------------------------------------------------------

@pytest.mark.parametrize("validator_model", ["model-under-test", " Model-Under-Test "])
def test_solver_refuses_validator_equal_to_model_under_test(validator_model):
    with pytest.raises(ValueError, match="Refusing to run"):
        Solver("http://stub/v1", validator_model, model_under_test="model-under-test", ask_fn=Mock())


def test_solver_requires_model_under_test():
    with pytest.raises(ValueError, match="model under test is required"):
        Solver("http://stub/v1", "validator-m", model_under_test="", ask_fn=Mock())


def test_cli_refuses_and_writes_nothing(tmp_path: Path, capsys):
    write_jsonl(tmp_path / "items.jsonl", [item()])
    write_jsonl(tmp_path / "variants.jsonl", [variant()])
    out = tmp_path / "validated.jsonl"
    code = validate_main([
        "--items", str(tmp_path / "items.jsonl"), "--variants", str(tmp_path / "variants.jsonl"),
        "--out", str(out), "--summary", str(tmp_path / "summary.json"),
        "--validator-address", "http://stub/v1", "--validator-model", "same-model",
        "--model-under-test", "same-model",
    ])
    assert code == 2
    assert "Refusing to run" in capsys.readouterr().err
    assert not out.exists()


# --- status logic with the solver (one test per branch) ----------------------------------

def test_status_passed(tmp_path: Path):
    ask = stub_ask({"eats  3.": "Answer: 13", "eats 3.": "Answer: 13"})
    [row] = run(tmp_path, [item()], [variant()], solver=make_solver(ask))
    assert row["validator_status"] == "passed"
    assert row["solver_check"]["status"] == "passed"
    ValidatedVariant.from_dict(row)


def test_status_flagged_by_solver(tmp_path: Path):
    ask = stub_ask({"eats  3.": "Answer: 19", "eats 3.": "Answer: 13"})
    [row] = run(tmp_path, [item()], [variant()], solver=make_solver(ask))
    assert row["validator_status"] == "flagged"
    assert "variant incorrectly" in row["validator_notes"]


def test_status_rejected_by_rules_does_not_ask_solver(tmp_path: Path):
    ask = stub_ask({})
    bad = variant(question="Sam has 17 eggs and eats 3. How many eggs are left?")
    [row] = run(tmp_path, [item()], [bad], solver=make_solver(ask))
    assert row["validator_status"] == "rejected"
    assert row["solver_check"] is None
    ask.assert_not_called()


def test_status_unverified_when_solver_fails_original(tmp_path: Path):
    ask = stub_ask({"eats 3.": "Answer: 12"})
    [row] = run(tmp_path, [item()], [variant()], solver=make_solver(ask))
    assert row["validator_status"] == "unverified"


def test_rule_flag_is_kept_when_solver_cannot_verify(tmp_path: Path):
    # Rule flag (a name disappeared) is more serious than "unverified".
    orig = item(question="Every day, Wendi eats 3 of 16 eggs. How many eggs are left?")
    v = variant(twist="paraphrase", family="llm",
                question="Every day, Nora eats 3 of 16 eggs. How many eggs are left?")
    ask = stub_ask({"Wendi": "Answer: 12"})
    [row] = run(tmp_path, [orig], [v], solver=make_solver(ask))
    assert row["validator_status"] == "flagged"
    assert "Solver" in row["validator_notes"]


def test_skip_model_checks_for_safe_family(tmp_path: Path):
    ask = stub_ask({})
    rows = run(tmp_path, [item()], [variant()], solver=make_solver(ask), skip_model_checks_for_safe=True)
    assert rows[0]["validator_status"] == "passed"
    assert rows[0]["solver_check"] is None
    ask.assert_not_called()


def test_validator_replies_are_cached_across_runs(tmp_path: Path):
    replies = {"eats  3.": "Answer: 13", "eats 3.": "Answer: 13"}
    first = stub_ask(replies)
    run(tmp_path, [item()], [variant()], solver=make_solver(first, tmp_path))
    assert first.call_count == 2
    second = stub_ask(replies)
    run(tmp_path, [item()], [variant()], solver=make_solver(second, tmp_path))
    second.assert_not_called()


# --- validator_summary.json ---------------------------------------------------------------

def test_summary_counts_per_twist_accuracy_and_model(tmp_path: Path):
    items = [item("item-1"), item("item-2", question="Ann has 10 pens and loses 4. How many pens are left?", answer="6")]
    variants = [
        variant("v-1", "item-1", twist="spacing"),                                  # passed
        variant("v-2", "item-1", twist="casing", question=ORIGINAL.lower()),        # passed
        variant("v-3", "item-2", twist="spacing",
                question="Ann has 10 pens and loses  4. How many pens are left?", answer="6"),  # unverified
        variant("v-4", "item-1", twist="spacing", answer="14"),                    # rejected (answer key)
    ]
    ask = stub_ask({"Ann has": "Answer: 7", "sam has": "Answer: 13", "eats  3.": "Answer: 13", "eats 3.": "Answer: 13"})
    summary_path = tmp_path / "runs" / "validator_summary.json"
    run(tmp_path, items, variants, solver=make_solver(ask), summary_path=summary_path)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["validator_model"] == "validator-m"
    assert summary["model_under_test"] == "model-under-test"
    assert summary["status_counts"] == {"passed": 2, "flagged": 0, "rejected": 1, "unverified": 1}
    assert summary["status_counts_per_twist"] == {
        "casing": {"passed": 1, "flagged": 0, "rejected": 0, "unverified": 0},
        "spacing": {"passed": 1, "flagged": 0, "rejected": 1, "unverified": 1},
    }
    assert summary["validator_accuracy_on_originals"] == {
        "n_items": 2, "correct": 1, "wrong": 1, "unreadable": 0, "accuracy": 0.5,
    }


def test_summary_without_solver_has_no_accuracy(tmp_path: Path):
    summary_path = tmp_path / "summary.json"
    run(tmp_path, [item()], [variant()], summary_path=summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["validator_model"] is None
    assert summary["validator_accuracy_on_originals"] is None
    assert summary["status_counts"]["passed"] == 1


def test_summary_is_byte_identical_on_rerun(tmp_path: Path):
    ask = stub_ask({"eats  3.": "Answer: 13", "eats 3.": "Answer: 13"})
    path = tmp_path / "summary.json"
    run(tmp_path, [item()], [variant()], solver=make_solver(ask), summary_path=path)
    first = path.read_bytes()
    run(tmp_path, [item()], [variant()], solver=make_solver(ask), summary_path=path)
    assert path.read_bytes() == first


# --- hand-check -----------------------------------------------------------------------------

def rows_for_handcheck() -> list[dict]:
    rows = []
    for twist, count in (("typos", 20), ("spacing", 3), ("casing", 15)):
        for i in range(count):
            rows.append({"variant_id": f"{twist}-{i}", "item_id": "item-1", "twist": twist,
                         "question": f"q {twist} {i}", "answer": "13", "validator_status": "passed"})
    return rows


def test_handcheck_sample_is_seeded_and_spread_across_twists():
    rows = rows_for_handcheck()
    first = sample_for_handcheck(rows, n=30, seed=42)
    assert [r["variant_id"] for r in first] == [r["variant_id"] for r in sample_for_handcheck(rows, n=30, seed=42)]
    assert [r["variant_id"] for r in first] != [r["variant_id"] for r in sample_for_handcheck(rows, n=30, seed=7)]
    assert len(first) == 30 and len({r["variant_id"] for r in first}) == 30
    twists = [r["twist"] for r in first]
    assert twists.count("spacing") == 3            # every variant of the small twist is used
    assert abs(twists.count("typos") - twists.count("casing")) <= 1
    assert sample_for_handcheck(rows, n=30, seed=42) == sample_for_handcheck(list(reversed(rows)), n=30, seed=42)


def test_handcheck_writes_valid_lines_and_prints_flaw_rates(tmp_path: Path):
    rows = rows_for_handcheck()
    out = tmp_path / "runs" / "handcheck.jsonl"
    answers = iter(["ok", "", "maybe", "flawed", "number changed", "skip", "", "q"])
    printed: list[str] = []
    rates = run_handcheck(rows, {"item-1": item()}, out, n=5, seed=1,
                          input_fn=lambda prompt: next(answers), print_fn=printed.append)

    lines = read_jsonl(out)
    assert [set(line) for line in lines] == [{"variant_id", "verdict", "note"}] * 3
    assert [line["verdict"] for line in lines] == ["ok", "flawed", "skip"]
    assert lines[1]["note"] == "number changed"
    assert rates["overall"] == {"ok": 1, "flawed": 1, "skip": 1, "flaw_rate": 0.5}
    assert "overall" in printed[-1] and "flaw rate" in printed[-1]
    assert ORIGINAL in "\n".join(printed)

    # A second session asks only the variants not yet checked.
    asked: list[str] = []
    more = iter(["ok", ""] * 5)
    run_handcheck(rows, {"item-1": item()}, out, n=5, seed=1,
                  input_fn=lambda prompt: (asked.append(prompt), next(more))[1], print_fn=lambda s: None)
    assert len(read_jsonl(out)) == 5
    assert len({line["variant_id"] for line in read_jsonl(out)}) == 5


def test_flaw_rate_per_twist():
    verdicts = [
        {"variant_id": "a", "verdict": "flawed", "note": ""},
        {"variant_id": "b", "verdict": "ok", "note": ""},
        {"variant_id": "c", "verdict": "ok", "note": ""},
        {"variant_id": "d", "verdict": "skip", "note": ""},
    ]
    rates = flaw_rates(verdicts, {"a": "typos", "b": "typos", "c": "casing", "d": "casing"})
    assert rates["overall"]["flaw_rate"] == pytest.approx(1 / 3)
    assert rates["per_twist"]["typos"]["flaw_rate"] == 0.5
    assert rates["per_twist"]["casing"] == {"ok": 1, "flawed": 0, "skip": 1, "flaw_rate": 0.0}

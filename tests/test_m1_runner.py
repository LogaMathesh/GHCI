"""Module 1: cache, adapter and runner (stub model, no network)."""
import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import httpx
from openai import APITimeoutError, BadRequestError, RateLimitError

from tools.check_files import ERROR, ITEMS, RECORDS, VALIDATED, check_run
from twisttest.analysis.stats import analyze
from twisttest.runner.adapter import RATE_LIMIT_MARGIN, RATE_LIMIT_RETRIES, ask, rate_limit_wait
from twisttest.runner.cache import ReplyCache
from twisttest.runner.run import main, record_id

CONTRACT_FIELDS = {
    "record_id", "item_id", "variant_id", "kind", "model", "run",
    "model_output", "extracted_answer", "correct", "failure_type",
}
OPTIONAL_FIELDS = {"temperature"}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def item(index: int, answer: str | None = None) -> dict:
    answer = str(index + 2) if answer is None else answer
    return {
        "item_id": f"gsm8k-test-{index}",
        "benchmark": "gsm8k",
        "question": f"Sam has {answer} apples. How many apples does Sam have?",
        "answer": answer,
    }


def variant(index: int, status: str = "passed", twist: str = "spacing", seed: int = 42) -> dict:
    base = item(index)
    return {
        "variant_id": f"{base['item_id']}__{twist}__1.0__{seed}",
        "item_id": base["item_id"],
        "twist": twist,
        "family": "safe",
        "strength": 1.0,
        "seed": seed,
        "control": False,
        "question": base["question"].replace("Sam has", "Sam  has"),
        "answer": base["answer"],
        "answer_changed": False,
        "validator_status": status,
        "validator_notes": "",
    }


def stub_ask(address, model, prompt, key=None, temperature=0.0):
    """Answers with the first number in the question part of the prompt."""
    question = prompt.split("Question:", 1)[-1]
    match = re.search(r"\d+", question)
    return f"Let me think.\nAnswer: {match.group(0)}" if match else "I do not know."


def run_args(root: Path, items: Path, out: Path, runs: int = 1, variants: Path | None = None) -> list[str]:
    args = [
        "--items", str(items),
        "--address", "http://127.0.0.1:8080/v1",
        "--model", "local-model",
        "--runs", str(runs),
        "--out", str(out),
        "--cache-dir", str(root / "cache"),
    ]
    if variants is not None:
        args += ["--variants", str(variants)]
    return args


# --- cache and adapter --------------------------------------------------------


def test_cache_hit_and_run_is_part_of_key(tmp_path: Path) -> None:
    cache = ReplyCache(tmp_path)
    call = Mock(side_effect=["first reply", "second run"])

    first = cache.get_or_call("model", "prompt", 0.0, 1, call)
    repeated = cache.get_or_call("model", "prompt", 0.0, 1, call)
    different_run = cache.get_or_call("model", "prompt", 0.0, 2, call)

    assert first == "first reply"
    assert repeated == "first reply"
    assert different_run == "second run"
    assert call.call_count == 2


def test_timeout_retries_three_times_with_short_backoff() -> None:
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Answer: 2"))])
    with patch("twisttest.runner.adapter.OpenAI") as openai_client, patch(
        "twisttest.runner.adapter.time.sleep"
    ) as sleep:
        create = openai_client.return_value.chat.completions.create
        create.side_effect = [
            APITimeoutError(request=Mock()),
            APITimeoutError(request=Mock()),
            APITimeoutError(request=Mock()),
            response,
        ]
        result = ask("http://localhost:8080/v1", "model", "prompt", "local", 0)

    assert result == "Answer: 2"
    assert create.call_count == 4
    assert [call.args[0] for call in sleep.call_args_list] == [0.25, 0.5, 1.0]


def rate_limit_error(message: str = "Rate limit reached. Please try again in 1.76s.") -> RateLimitError:
    request = httpx.Request("POST", "http://localhost:8080/v1/chat/completions")
    return RateLimitError(message, response=httpx.Response(429, request=request), body=None)


def reply(text: str = "Answer: 2") -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def test_rate_limit_waits_as_the_message_says_then_succeeds(capsys) -> None:
    with patch("twisttest.runner.adapter.OpenAI") as openai_client, patch(
        "twisttest.runner.adapter.time.sleep"
    ) as sleep:
        create = openai_client.return_value.chat.completions.create
        create.side_effect = [rate_limit_error(), rate_limit_error("Please try again in 500ms."), reply()]
        result = ask("http://localhost:8080/v1", "model", "prompt", "local", 0)

    assert result == "Answer: 2"
    assert create.call_count == 3
    waits = [call.args[0] for call in sleep.call_args_list]
    assert waits == pytest.approx([1.76 + RATE_LIMIT_MARGIN, 0.5 + RATE_LIMIT_MARGIN])
    err = capsys.readouterr().err.splitlines()
    assert err == ["rate limited, waiting 2.26s (retry 1/8)", "rate limited, waiting 1s (retry 2/8)"]


def test_rate_limit_without_a_time_backs_off_exponentially_to_60s() -> None:
    assert [rate_limit_wait(rate_limit_error("Too many requests"), n) for n in range(1, 9)] == [
        2, 4, 8, 16, 32, 60, 60, 60]


def test_rate_limit_gives_up_after_8_retries_with_the_original_error(capsys) -> None:
    errors = [rate_limit_error(f"Too many requests ({n})") for n in range(9)]
    with patch("twisttest.runner.adapter.OpenAI") as openai_client, patch(
        "twisttest.runner.adapter.time.sleep"
    ) as sleep:
        create = openai_client.return_value.chat.completions.create
        create.side_effect = errors
        with pytest.raises(RateLimitError) as raised:
            ask("http://localhost:8080/v1", "model", "prompt", "local", 0)

    assert raised.value is errors[-1]
    assert create.call_count == RATE_LIMIT_RETRIES + 1 == 9
    assert sleep.call_count == 8
    assert capsys.readouterr().err.splitlines()[-1] == "rate limited, waiting 60s (retry 8/8)"


def test_other_api_errors_are_not_retried() -> None:
    request = httpx.Request("POST", "http://localhost:8080/v1/chat/completions")
    error = BadRequestError("bad request", response=httpx.Response(400, request=request), body=None)
    with patch("twisttest.runner.adapter.OpenAI") as openai_client, patch(
        "twisttest.runner.adapter.time.sleep"
    ) as sleep:
        create = openai_client.return_value.chat.completions.create
        create.side_effect = [error, reply()]
        with pytest.raises(BadRequestError):
            ask("http://localhost:8080/v1", "model", "prompt", "local", 0)
    assert create.call_count == 1
    sleep.assert_not_called()


# --- runner -------------------------------------------------------------------


def test_resume_does_not_duplicate_or_call_model_again(tmp_path: Path, capsys) -> None:
    items, out = tmp_path / "items.jsonl", tmp_path / "records.jsonl"
    write_jsonl(items, [item(0, "2")])
    args = run_args(tmp_path, items, out)

    first = Mock(return_value="Answer: 2")
    assert main(args, ask_fn=first) == 0
    first.assert_called_once()

    second = Mock(return_value="Answer: 999")
    assert main(args, ask_fn=second) == 0
    second.assert_not_called()
    records = read_jsonl(out)
    assert len(records) == 1
    assert records[0]["correct"] is True
    assert "skipped gsm8k-test-0__run1" in capsys.readouterr().out


def test_resume_without_cache_still_skips_existing_record_ids(tmp_path: Path) -> None:
    items, out = tmp_path / "items.jsonl", tmp_path / "records.jsonl"
    write_jsonl(items, [item(0), item(1)])
    assert main(run_args(tmp_path, items, out, runs=2), ask_fn=stub_ask) == 0
    (tmp_path / "cache").rename(tmp_path / "old-cache")  # no cache: only the output file prevents repeats

    again = Mock(side_effect=stub_ask)
    assert main(run_args(tmp_path, items, out, runs=3), ask_fn=again) == 0
    assert again.call_count == 2  # only run 3 of the two items is new
    ids = [r["record_id"] for r in read_jsonl(out)]
    assert len(ids) == len(set(ids)) == 6


def test_existing_output_with_duplicate_record_ids_is_an_error(tmp_path: Path) -> None:
    items, out = tmp_path / "items.jsonl", tmp_path / "records.jsonl"
    write_jsonl(items, [item(0)])
    assert main(run_args(tmp_path, items, out), ask_fn=stub_ask) == 0
    line = out.read_text(encoding="utf-8")
    out.write_text(line + line, encoding="utf-8")

    with pytest.raises(ValueError, match=r"records\.jsonl:2: duplicate record_id 'gsm8k-test-0__run1'"):
        main(run_args(tmp_path, items, out), ask_fn=stub_ask)


def test_records_have_exactly_the_contract_fields_and_types(tmp_path: Path) -> None:
    items, variants, out = tmp_path / "items.jsonl", tmp_path / "validated.jsonl", tmp_path / "records.jsonl"
    write_jsonl(items, [item(0), item(1)])
    write_jsonl(variants, [variant(0)])
    def ask_fn(address, model, prompt, key=None, temperature=0.0):
        return "No idea." if "3 apples" in prompt else stub_ask(address, model, prompt)  # item 1 unreadable

    assert main(run_args(tmp_path, items, out, runs=2, variants=variants), ask_fn=ask_fn) == 0
    records = read_jsonl(out)
    assert len(records) == (2 + 1) * 2
    for record in records:
        assert CONTRACT_FIELDS <= set(record) <= CONTRACT_FIELDS | OPTIONAL_FIELDS
        assert isinstance(record["record_id"], str)
        assert isinstance(record["item_id"], str)
        assert record["kind"] in ("original", "twisted")
        assert isinstance(record["model"], str)
        assert isinstance(record["run"], int) and not isinstance(record["run"], bool)
        assert isinstance(record["model_output"], str)
        assert record["correct"] is None or isinstance(record["correct"], bool)
        assert record["extracted_answer"] is None or isinstance(record["extracted_answer"], str)
        if record["kind"] == "original":
            assert record["variant_id"] is None
            assert record["record_id"] == record_id(record["item_id"], record["run"])
        else:
            assert record["variant_id"] == variant(0)["variant_id"]
            assert record["record_id"] == record_id(record["variant_id"], record["run"])
        expected_failure = {True: None, False: "wrong_answer", None: "unreadable"}[record["correct"]]
        assert record["failure_type"] == expected_failure
        assert "question" not in record and "answer" not in record

    unreadable = [r for r in records if r["item_id"] == "gsm8k-test-1" and r["kind"] == "original"]
    assert [r["correct"] for r in unreadable] == [None, None]
    assert all(r["extracted_answer"] is None for r in unreadable)


def test_wrong_answer_has_failure_type_wrong_answer(tmp_path: Path) -> None:
    items, out = tmp_path / "items.jsonl", tmp_path / "records.jsonl"
    write_jsonl(items, [item(0, "2")])
    assert main(run_args(tmp_path, items, out), ask_fn=Mock(return_value="Answer: 3")) == 0
    [record] = read_jsonl(out)
    assert record["correct"] is False
    assert record["extracted_answer"] == "3"
    assert record["failure_type"] == "wrong_answer"


def test_exact_answer_mode_scores_text_answers(tmp_path: Path) -> None:
    items, out = tmp_path / "items.jsonl", tmp_path / "records.jsonl"
    write_jsonl(items, [{
        "item_id": "label-1",
        "benchmark": "custom",
        "question": "What color is the sky?",
        "answer": "Blue",
    }])
    args = run_args(tmp_path, items, out) + ["--answer-mode", "exact"]
    assert main(args, ask_fn=Mock(return_value="Answer: blue.")) == 0
    [record] = read_jsonl(out)
    assert record["extracted_answer"] == "blue"
    assert record["correct"] is True


def test_only_passed_variants_are_run_and_skips_are_counted(tmp_path: Path, capsys) -> None:
    items, variants, out = tmp_path / "items.jsonl", tmp_path / "validated.jsonl", tmp_path / "records.jsonl"
    write_jsonl(items, [item(0)])
    write_jsonl(variants, [
        variant(0, "passed", seed=1),
        variant(0, "rejected", seed=2),
        variant(0, "flagged", seed=3),
        variant(0, "unverified", seed=4),
        variant(0, "rejected", seed=5),
    ])
    asked = Mock(side_effect=stub_ask)
    assert main(run_args(tmp_path, items, out, variants=variants), ask_fn=asked) == 0

    records = read_jsonl(out)
    assert [r["kind"] for r in records] == ["original", "twisted"]
    assert records[1]["variant_id"] == variant(0, seed=1)["variant_id"]
    assert asked.call_count == 2
    printed = capsys.readouterr().out
    assert "1 passed will be run, 4 skipped (validator_status not passed)" in printed
    assert "Variants skipped (validator_status not passed): 4 (flagged: 1, rejected: 2, unverified: 1)" in printed


@pytest.mark.parametrize("field", ["variant_id", "item_id", "question", "answer", "validator_status"])
def test_variant_missing_required_field_names_file_and_line(tmp_path: Path, field: str) -> None:
    items, variants, out = tmp_path / "items.jsonl", tmp_path / "validated.jsonl", tmp_path / "records.jsonl"
    write_jsonl(items, [item(0)])
    broken = variant(0, seed=2)
    del broken[field]
    write_jsonl(variants, [variant(0, seed=1), broken])

    with pytest.raises(ValueError, match=rf"validated\.jsonl:2: missing required field\(s\): {field}"):
        main(run_args(tmp_path, items, out, variants=variants), ask_fn=stub_ask)


def test_item_missing_required_field_names_file_and_line(tmp_path: Path) -> None:
    items, out = tmp_path / "items.jsonl", tmp_path / "records.jsonl"
    write_jsonl(items, [item(0), {"id": "gsm8k-test-1", "question": "q", "answer": "1"}])
    with pytest.raises(ValueError, match=r"items\.jsonl:2: missing required field\(s\): item_id"):
        main(run_args(tmp_path, items, out), ask_fn=stub_ask)


def test_summary_prints_original_score_and_unreadable_count(tmp_path: Path, capsys) -> None:
    items, variants, out = tmp_path / "items.jsonl", tmp_path / "validated.jsonl", tmp_path / "records.jsonl"
    write_jsonl(items, [item(0, "2"), item(1, "3"), item(2, "4")])
    write_jsonl(variants, [variant(0)])
    replies = {"Sam has 2 ": "Answer: 2", "Sam has 3 ": "Answer: 99", "Sam has 4 ": "no number here"}

    def ask_fn(address, model, prompt, key=None, temperature=0.0):
        return next(reply for marker, reply in replies.items() if marker in prompt.replace("  ", " "))

    assert main(run_args(tmp_path, items, out, variants=variants), ask_fn=ask_fn) == 0
    printed = capsys.readouterr().out
    # originals: 1 correct, 1 wrong, 1 unreadable -> 1 of 2 readable = 50%
    assert "Original score: 50.0% (1 of 2 readable answers correct)" in printed
    assert "Unreadable answers: 1 (original 1, twisted 0)" in printed
    assert "Twisted questions run: 1 (1 records)" in printed


# --- integration with Module 4 --------------------------------------------------


def test_runner_output_passes_checker_and_feeds_analysis(tmp_path: Path) -> None:
    items_path = tmp_path / "items.jsonl"
    validated_path = tmp_path / "validated.jsonl"
    records_path = tmp_path / "records.jsonl"
    write_jsonl(items_path, [item(i) for i in range(5)])
    validated_rows = [variant(i) for i in range(3)] + [variant(3, "rejected")]
    write_jsonl(validated_path, validated_rows)

    assert main(run_args(tmp_path, items_path, records_path, runs=2, variants=validated_path), ask_fn=stub_ask) == 0
    records = read_jsonl(records_path)
    assert len(records) == (5 + 3) * 2

    problems = check_run({RECORDS: records_path, VALIDATED: validated_path, ITEMS: items_path})
    errors = [p for p in problems if p.severity == ERROR]
    assert errors == [], [p.message for p in errors]

    groups = analyze(records, validated_rows)
    twisted = [g for g in groups if g["twist"] == "spacing"]
    assert twisted and twisted[0]["n_pairs"] > 0

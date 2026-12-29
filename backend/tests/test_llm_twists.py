"""LLM rephrasing with a stub model. No network and no real keys."""
import json
from unittest.mock import Mock, patch

import httpx
import pytest
from openai import APIStatusError, APITimeoutError

from twisttest import bridge
from twisttest.twists import rewrite
from twisttest.twists.base import Item
from twisttest.twists.generate import main as generate_main
from twisttest.twists.llm import (STYLES, LlmTwist, build_prompt, check_rewrite, clean_reply,
                                  labels_for, load_replies, parse_batch, rewrite_key)
from twisttest.twists.registry import REGISTRY

QUESTION = "Sam has 12 apples and eats half of them. How many apples are left?"
GOOD = "Out of 12 apples, half are eaten by Sam. How many apples remain?"
ITEM = Item("gsm8k-test-0", "gsm8k", QUESTION, "6")


def fetch(path, replies, items=(ITEM,), styles=("passive",), model="stub", prompts=None,
          **batching):
    """`replies` holds one {label: {style: rewrite}} dict per expected API call."""
    replies = iter(replies)

    def stub(prompt):
        if prompts is not None:
            prompts.append(prompt)
        return json.dumps(next(replies))

    return rewrite.fetch(list(items), list(styles), stub, model, 0.0, path,
                         sleep=lambda _: None, **batching)


def passive(text):
    return {"p1": {"passive": text}}


def numbered_items(count):
    return [Item(f"gsm8k-test-{n}", "gsm8k", f"Box {n} holds {n + 10} pens. How many pens?",
                 str(n + 10)) for n in range(count)]


def answers(items, styles=("passive",)):
    """A well-behaved reply for one call covering `items`."""
    return {label: {s: f"{s}: {item.question}" for s in styles}
            for label, item in zip(labels_for(len(items)), items)}


def test_every_style_is_a_registered_llm_twist():
    for style in STYLES:
        twist = REGISTRY[f"llm_{style}"]
        assert (twist.family, twist.control) == ("llm", False)
        prompt = build_prompt([style], [QUESTION])
        assert QUESTION in prompt and STYLES[style] in prompt and "Do not solve" in prompt


def test_several_questions_and_styles_share_one_call(tmp_path):
    items, prompts, path = numbered_items(5), [], tmp_path / "r.jsonl"
    counts = fetch(path, [answers(items, STYLES)], items=items, styles=STYLES, prompts=prompts)
    assert counts == {"calls": 1, "saved": 5 * len(STYLES), "reused": 0, "failed": 0}
    assert all(prompts[0].count(item.question) == 1 for item in items)
    # Each rewrite is filed under the question it came from.
    saved = load_replies(path)
    for item in items:
        assert saved[rewrite_key("passive", item.question)]["reply"] == f"passive: {item.question}"


def test_questions_are_split_into_batches(tmp_path):
    items = numbered_items(12)
    replies = [answers(items[0:5]), answers(items[5:10]), answers(items[10:])]
    counts = fetch(tmp_path / "r.jsonl", replies, items=items)
    assert (counts["calls"], counts["saved"]) == (3, 12)
    ten = fetch(tmp_path / "t.jsonl", [answers(items[:10]), answers(items[10:])], items=items,
                questions_per_call=10)
    assert (ten["calls"], ten["saved"]) == (2, 12)


def test_changing_the_batch_size_reuses_saved_rewrites(tmp_path):
    items, path, prompts = numbered_items(4), tmp_path / "r.jsonl", []
    fetch(path, [answers(items[:2])], items=items[:2], questions_per_call=2)
    counts = fetch(path, [answers(items[2:])], items=items, questions_per_call=10, prompts=prompts)
    assert counts == {"calls": 1, "saved": 2, "reused": 2, "failed": 0}
    assert items[0].question not in prompts[0] and items[2].question in prompts[0]


def test_styles_per_call_splits_the_styles(tmp_path):
    styles = ("passive", "formal", "simple")
    counts = fetch(tmp_path / "r.jsonl",
                   [answers([ITEM], styles[:2]), answers([ITEM], styles[2:])],
                   styles=styles, styles_per_call=2)
    assert (counts["calls"], counts["saved"]) == (2, 3)


def test_only_missing_rewrites_are_asked_again(tmp_path):
    items, path, prompts = numbered_items(2), tmp_path / "r.jsonl", []
    # The model left the second question out of its reply.
    first = fetch(path, [answers(items[:1])], items=items)
    assert (first["saved"], first["failed"]) == (1, 1)
    second = fetch(path, [answers(items[1:])], items=items, prompts=prompts)
    assert second == {"calls": 1, "saved": 1, "reused": 1, "failed": 0}
    assert items[0].question not in prompts[0]


def test_batch_reply_parsing():
    wrapped = ('Here you go:\n```json\n{"p1": {"passive": "a", "formal": 3, "extra": "x"},'
               ' "p2": "oops"}\n```')
    assert parse_batch(wrapped, ["p1", "p2"], ["passive", "formal"]) == {
        "p1": {"passive": "a"}, "p2": {}}
    for bad in ("no json here", '{"p1": {"passive": "cut off', '{"p1": "a" "b"}'):
        with pytest.raises(ValueError, match="JSON"):
            parse_batch(bad, ["p1"], ["passive"])


def test_unreadable_reply_is_counted_and_not_saved(tmp_path):
    path = tmp_path / "r.jsonl"
    counts = rewrite.fetch([ITEM], ["passive", "formal"], lambda prompt: "sorry", "stub", 0.0,
                           path, sleep=lambda _: None)
    assert counts == {"calls": 1, "saved": 0, "reused": 0, "failed": 2}
    assert load_replies(path) == {}


@pytest.mark.parametrize("text, problem", [
    (GOOD, None),
    ("", "empty reply"),
    (QUESTION.upper(), "unchanged"),
    ("Sam eats half of 13 apples. How many are left?", "numbers changed"),
    ("Sam eats half the apples. How many are left?", "numbers changed"),
    ("Sam has 12 apples, 0 pears, and eats half. How many are left?", "numbers changed"),
    ("Sam has 12 apples and eats twice that. How many are left?", "number words changed"),
    ("Sam has 12 apples and eats 6. How many are left?", "numbers changed"),
    (GOOD + " Really." * 40, "far longer than the original"),
])
def test_code_checks(text, problem):
    assert check_rewrite(QUESTION, text) == problem


def test_same_value_written_differently_is_accepted():
    assert check_rewrite("A pen is $1.5 and a car $1,000.", "A car is $1000 and a pen $1.50.") is None
    assert check_rewrite("A pen is $1.5.", "A pen costs $15.") == "numbers changed"


def test_idiomatic_one_is_allowed():
    assert check_rewrite(QUESTION, "So, every single one of Sam's 12 apples, half get eaten?") is None


@pytest.mark.parametrize("reply", [f'"{GOOD}"', f"```\n{GOOD}\n```", f"Rewritten problem: {GOOD}"])
def test_reply_wrapping_is_removed(reply):
    assert clean_reply(reply) == GOOD


def test_replies_are_saved_and_reused(tmp_path):
    path = tmp_path / "replies.jsonl"
    assert fetch(path, [passive(GOOD)]) == {"calls": 1, "saved": 1, "reused": 0, "failed": 0}
    assert fetch(path, []) == {"calls": 0, "saved": 0, "reused": 1, "failed": 0}
    # A different question is a different prompt, so the old reply is not reused.
    other = Item("gsm8k-test-1", "gsm8k", "Ann has 4 pens. How many?", "4")
    assert fetch(path, [passive("Ann owns 4 pens. How many?")], items=(other,))["saved"] == 1
    assert len(load_replies(path)) == 2
    with pytest.raises(ValueError, match="another --replies file"):
        fetch(path, [passive(GOOD)], model="another-model")


def test_failed_call_is_counted_and_not_saved(tmp_path):
    def broken(prompt):
        raise RuntimeError("HTTP 429")

    path = tmp_path / "replies.jsonl"
    counts = rewrite.fetch([ITEM], ["passive"], broken, "stub", 0.0, path, sleep=lambda _: None)
    assert (counts["calls"], counts["failed"]) == (1, 1) and load_replies(path) == {}


def test_twist_builds_a_contract_variant_or_explains_the_skip(tmp_path):
    path = tmp_path / "replies.jsonl"
    twist = LlmTwist("passive", path)
    assert twist.apply(ITEM, 1.0, 42) is None
    assert twist.why_skipped(ITEM) == "no saved reply"
    fetch(path, [passive(GOOD)])
    variant = LlmTwist("passive", path).apply(ITEM, 1.0, 42)
    assert variant.variant_id == "gsm8k-test-0__llm_passive__1.0__42"
    assert (variant.family, variant.question, variant.answer, variant.answer_changed) == (
        "llm", GOOD, "6", False)
    # Unchecked LLM output must never reach a score.
    with pytest.raises(ValueError, match="safe-family"):
        bridge.runner_variants([vars(variant)], allow_unchecked=True)


def test_generate_is_offline_reproducible_and_reports_reasons(tmp_path, capsys):
    items, replies = tmp_path / "items.jsonl", tmp_path / "replies.jsonl"
    items.write_text(json.dumps(vars(ITEM)) + "\n", encoding="utf-8")
    fetch(replies, [{"p1": {"passive": GOOD, "formal": "Sam has 99 apples."}}],
          styles=("passive", "formal"))
    outputs = [tmp_path / "a.jsonl", tmp_path / "b.jsonl"]
    with patch("twisttest.runner.adapter.OpenAI", side_effect=AssertionError("network")):
        for out in outputs:
            generate_main(["--items", str(items), "--twist", "llm_passive", "--twist",
                           "llm_formal", "--replies", str(replies), "--out", str(out)])
    assert outputs[0].read_bytes() == outputs[1].read_bytes()
    assert len(outputs[0].read_text(encoding="utf-8").splitlines()) == 1
    assert "skipped because: numbers changed 1" in capsys.readouterr().out


def status_error(code, message):
    request = httpx.Request("POST", "http://stub")
    return APIStatusError(message, response=httpx.Response(code, request=request), body=None)


def test_caller_rotates_keys_drops_bad_ones_and_hides_them(capsys):
    used = []

    def fake_send(model, prompt, key, temperature):
        used.append(key)
        if key == "secret-bad":
            raise status_error(401, "key secret-bad is invalid")
        if len(used) == 2:
            raise status_error(429, "slow down")
        return "fine"

    caller = rewrite.Caller(["secret-bad", "secret-good"], "m", 0.0, sleep=lambda _: None)
    with patch.object(rewrite, "send", fake_send):
        assert caller("p") == "fine"
    assert caller.keys == ["secret-good"] and used[0] == "secret-bad"
    assert caller.requests == len(used)
    assert "secret" not in capsys.readouterr().out


def test_caller_gives_up():
    def always_throttled(*args):
        raise status_error(429, "slow down")

    waits = []
    caller = rewrite.Caller(["k1"], "m", 0.0, sleep=waits.append)
    with patch.object(rewrite, "send", always_throttled), pytest.raises(RuntimeError, match="429"):
        caller("p")
    assert len(waits) == rewrite.ATTEMPTS


def test_a_timeout_is_not_retried():
    calls = []

    def slow(*args):
        calls.append(1)
        raise APITimeoutError(request=httpx.Request("POST", "http://stub"))

    caller = rewrite.Caller(["k1", "k2"], "m", 0.0, sleep=lambda _: None)
    with patch.object(rewrite, "send", slow), pytest.raises(RuntimeError, match="smaller"):
        caller("p")
    assert len(calls) == 1


def test_send_makes_one_call_and_rejects_a_cut_off_reply():
    with patch.object(rewrite, "OpenAI") as client:
        choice = client.return_value.chat.completions.create.return_value.choices = [Mock()]
        choice[0].finish_reason, choice[0].message.content = "stop", "{}"
        assert rewrite.send("m", "p", "k", 0.0) == "{}"
        assert client.call_args.kwargs["max_retries"] == 0
        choice[0].finish_reason = "length"
        with pytest.raises(ValueError, match="cut off"):
            rewrite.send("m", "p", "k", 0.0)


def test_settings_read_numbered_keys(tmp_path, monkeypatch):
    for name in (*rewrite.KEY_NAMES, "GEMINI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    env = tmp_path / ".env"
    env.write_text("GEMINI_API_KEY_1=a\nGEMINI_API_KEY_2=b\nGEMINI_API_KEY=a\nGEMINI_MODEL=m\n",
                   encoding="utf-8-sig")
    assert rewrite.load_settings(env) == (["a", "b"], "m")

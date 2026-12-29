import json
import re
from collections import Counter
from dataclasses import asdict

import pytest

from twisttest.twists.base import Item
from twisttest.twists.generate import main, parse_specs, read_items
from twisttest.twists.names import FEMALE, MALE
from twisttest.twists.registry import REGISTRY

QUESTION = (
    "Janet has 3 packs of 12 pencils and gives away 5 pencils to her friends. "
    "She then buys twice as many markers for $1,200. How many pencils are left?"
)
CONTRACT_FIELDS = [
    "variant_id", "item_id", "twist", "family", "strength",
    "seed", "control", "question", "answer", "answer_changed",
]
SEEDS = range(25)


def item(question=QUESTION, item_id="gsm8k-test-0", answer="31"):
    return Item(item_id, "gsm8k", question, answer)


def apply(name, question=QUESTION, strength=None, seed=42):
    twist = REGISTRY[name]
    return twist.apply(item(question), strength or twist.default_strength, seed)


def numbers(text):
    return Counter(re.findall(r"\d+(?:[.,]\d+)*", text))


def test_registry_families_and_controls():
    assert set(REGISTRY) == {
        "rename_person", "spacing", "casing", "typos", "digits_as_words", "arabic_digits",
    }
    assert {n for n, t in REGISTRY.items() if t.control} == {"rename_person", "spacing", "casing"}
    assert all(t.family == "safe" and t.name == n for n, t in REGISTRY.items())


def test_variant_matches_the_contract():
    row = asdict(apply("arabic_digits"))
    assert list(row) == CONTRACT_FIELDS
    assert row["variant_id"] == "gsm8k-test-0__arabic_digits__1.0__42"
    assert (row["item_id"], row["family"], row["control"]) == ("gsm8k-test-0", "safe", False)


@pytest.mark.parametrize("name", ["typos", "spacing", "casing", "rename_person"])
def test_numbers_and_answer_are_preserved(name):
    for seed in SEEDS:
        variant = apply(name, seed=seed, strength=1.0)
        assert variant.question != QUESTION
        assert numbers(variant.question) == numbers(QUESTION)
        assert (variant.answer, variant.answer_changed) == ("31", False)


@pytest.mark.parametrize("name", list(REGISTRY))
def test_same_seed_same_variant(name):
    question = "Janet has 12 apples and eats 5 of them. How many apples remain?"
    first = apply(name, question)
    assert first == apply(name, question)
    assert (first.answer, first.answer_changed) == ("31", False)


def test_typos_leave_digit_tokens_and_quantity_words_alone():
    question = "Sam bought three dozen 16-ounce bottles, twice, and half remained for $4.50 each."
    for seed in SEEDS:
        words = apply("typos", question, strength=1.0, seed=seed).question.split()
        for kept in ("three", "dozen", "16-ounce", "twice,", "half", "$4.50"):
            assert kept in words


def test_typos_swap_only_inner_letters_and_strengths_nest():
    def changed(variant):
        return {i for i, (a, b) in enumerate(zip(QUESTION.split(), variant.question.split())) if a != b}

    for seed in SEEDS:
        low, high = (apply("typos", strength=s, seed=seed) for s in (0.1, 0.5))
        assert changed(low) < changed(high)
        for before, after in zip(QUESTION.split(), high.question.split()):
            assert sorted(before) == sorted(after)
            assert (before[0], before[-1]) == (after[0], after[-1])


def test_spacing_only_adds_spaces():
    variant = apply("spacing", strength=0.5)
    assert variant.question.split() == QUESTION.split()
    assert len(variant.question) > len(QUESTION)


def test_rename_keeps_the_pronoun_group_and_all_mentions():
    question = "Janet has 3 cats. Janet's friend Mary has 4. How many cats?"
    for seed in SEEDS:
        renamed = apply("rename_person", question, seed=seed).question
        used = [name for name in FEMALE + MALE if re.search(rf"\b{name}\b", renamed)]
        assert len(used) == 2 and set(used) <= set(FEMALE)
        assert ("Janet" in used) != ("Mary" in used)
        assert renamed.count("Janet") in (0, 2)


def test_rename_skips_when_no_listed_name():
    assert apply("rename_person", "A robe takes 2 bolts of fiber.") is None
    # Case-sensitive, whole words only.
    assert apply("rename_person", "The janet and the Samson cost 2 dollars.") is None


def test_name_list():
    assert len(set(FEMALE + MALE)) == len(FEMALE + MALE) >= 100
    assert not any(name.endswith("s") for name in FEMALE + MALE)


def test_digits_as_words_converts_every_integer():
    question = "5 boxes hold 1,200 pens (105 red). Sam takes 21. How many are left in 0 bags?"
    assert apply("digits_as_words", question).question == (
        "Five boxes hold one thousand two hundred pens (one hundred and five red). "
        "Sam takes twenty-one. How many are left in zero bags?"
    )


@pytest.mark.parametrize("unsafe", [
    "$12.50", "$12", "$ 12", "15%", "15 %", "15 percent", "3rd", "2.5", "1/2", "3:00", "3-4",
    "16-ounce", "-5", "007", "1000000", "5 million", "4 hundred", "May 5", "in 1999", "x2",
])
def test_digits_as_words_rejects_unsafe_numbers(unsafe):
    # One unsafe number means nothing is converted, including the safe "7".
    assert apply("digits_as_words", f"Sam has 7 pens and then {unsafe} appears.") is None


def test_arabic_digits_leaves_no_ascii_digit():
    variant = apply("arabic_digits")
    assert not re.search(r"[0-9]", variant.question)
    assert "$١,٢٠٠" in variant.question
    assert variant.answer == "31"


@pytest.mark.parametrize("name", ["arabic_digits", "digits_as_words"])
def test_nothing_to_change_is_a_skip(name):
    assert apply(name, "How many days are in a week?") is None


def test_casing_already_lowercase_is_a_skip():
    assert apply("casing", "how many?") is None


def test_strength_is_validated():
    assert parse_specs(["typos:0.05,0.10,0.20", "arabic_digits"]) == [
        ("typos", 0.05), ("typos", 0.1), ("typos", 0.2), ("arabic_digits", 1.0),
    ]
    for bad in (["typos:0"], ["typos:1.5"], ["casing:0.5"], ["nope"], ["typos:0.1,0.10"]):
        with pytest.raises(ValueError):
            parse_specs(bad)


def write_items(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def test_reads_only_the_contract_format(tmp_path):
    path = tmp_path / "items.jsonl"
    good = {"item_id": "a", "benchmark": "gsm8k", "question": "q", "answer": "1"}
    write_items(path, [good])
    assert read_items(path) == [Item("a", "gsm8k", "q", "1")]
    write_items(path, [{"id": "a", "question": "q", "answer": "1"}])
    with pytest.raises(ValueError, match="twisttest.bridge"):
        read_items(path)
    write_items(path, [{k: v for k, v in good.items() if k != "benchmark"}])
    with pytest.raises(ValueError, match="benchmark"):
        read_items(path)
    write_items(path, [good, good])
    with pytest.raises(ValueError, match="duplicate"):
        read_items(path)


def test_generate_is_byte_identical_and_prints_skips(tmp_path, capsys):
    items = tmp_path / "items.jsonl"
    write_items(items, [
        {"item_id": "gsm8k-test-0", "benchmark": "gsm8k", "question": QUESTION, "answer": "31"},
        {"item_id": "gsm8k-test-1", "benchmark": "gsm8k",
         "question": "A robe takes 2 bolts of blue fiber. How many bolts?", "answer": "2"},
    ])
    outputs = [tmp_path / "a.jsonl", tmp_path / "b.jsonl"]
    for out in outputs:
        assert main(["--items", str(items), "--twist", "typos:0.1,0.2",
                     "--twist", "arabic_digits", "--twist", "rename_person",
                     "--seed", "42", "--out", str(out)]) == 0
    assert outputs[0].read_bytes() == outputs[1].read_bytes()
    assert "٣" in outputs[0].read_text(encoding="utf-8")  # not \u-escaped
    rows = [json.loads(line) for line in outputs[0].read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 7 and len({r["variant_id"] for r in rows}) == 7
    printed = capsys.readouterr().out
    assert re.search(r"rename_person\s+1\.0\s+1\s+1", printed)
    assert re.search(r"arabic_digits\s+1\.0\s+2\s+0", printed)


@pytest.mark.parametrize("strength", [0.05, 0.1, 0.2, 0.5, 1.0])
def test_typos_never_touch_quantity_linking_words(strength):
    linking = ["each", "every", "per", "all", "both", "total", "altogether", "remainder",
               "remaining", "more", "less", "fewer", "many", "much", "times", "another", "twice", "half"]
    question = (
        "Every day, each of both farmers sells altogether more apples than fewer pears and less plums, "
        "twice per morning, half the remainder, many times as much, another total of all remaining."
    )
    item = Item("q-linking", "gsm8k", question, "1")
    variant = REGISTRY["typos"].apply(item, strength, 42)
    assert variant is not None  # other words ("farmers", "apples", ...) still get typos
    words = {w.lower() for w in re.findall(r"[A-Za-z]+", variant.question)}
    for word in linking:
        assert word in words, word

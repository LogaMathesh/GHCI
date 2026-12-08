import pytest

from tools.make_sample_records import generate, generate_items
from twisttest.analysis.failures import pick_examples
from twisttest.analysis.labels import label_row
from twisttest.analysis.noise import noise_floor
from twisttest.analysis.stats import analyze


def labelled(records, validated):
    noise = noise_floor(records)
    return [{**row, "label": label_row(row, noise)} for row in analyze(records, validated)]


def tiny(outcomes, twist="typos", control=False, status="passed"):
    """One run; outcomes is a list of (original_correct, twisted_correct)."""
    records, validated = [], []
    for i, (before, after) in enumerate(outcomes):
        item = f"{twist}-{status}-{i}"
        variant_id = f"{item}__{twist}__1.0__42"
        base = {"item_id": item, "model": "m", "run": 1, "model_output": "o", "extracted_answer": "1"}
        records.append({**base, "variant_id": None, "kind": "original", "correct": before})
        records.append({**base, "variant_id": variant_id, "kind": "twisted", "correct": after})
        validated.append({"variant_id": variant_id, "item_id": item, "twist": twist, "strength": 1.0,
                          "control": control, "question": "twisted?", "answer": "1",
                          "validator_status": status})
    return records, validated


@pytest.fixture(scope="module")
def sample():
    records, validated = generate(items=1000, runs=3, twisted_runs=2)
    items = {item["item_id"]: item for item in generate_items(items=1000, runs=3)}
    return records, validated, items, labelled(records, validated)


def test_same_seed_gives_the_same_five(sample):
    records, validated, items, rows = sample
    first = pick_examples(records, validated, items, rows)
    assert len(first["examples"]) == 5
    assert first["chosen_because"] == "largest real drop"
    assert first == pick_examples(records, validated, items, rows)
    # The order of the input lines does not matter either.
    assert first == pick_examples(records[::-1], validated[::-1], items, rows)
    assert first != pick_examples(records, validated, items, rows, seed=43)


def test_examples_are_usable_right_to_wrong_pairs(sample):
    records, validated, items, rows = sample
    result = pick_examples(records, validated, items, rows, k=50)
    variants = {v["variant_id"]: v for v in validated}
    by_key = {(r["item_id"], r["variant_id"], r["run"]): r for r in records}
    assert len(result["examples"]) == 50
    for example in result["examples"]:
        variant = variants[example["variant_id"]]
        before = by_key[example["item_id"], None, example["run"]]
        after = by_key[example["item_id"], example["variant_id"], example["run"]]
        assert before["correct"] is True and after["correct"] is False
        assert variant["validator_status"] == "passed" and not variant["control"]
        assert {"twist": variant["twist"], "strength": variant["strength"]} == result["group"]
        assert example["original_question"] == items[example["item_id"]]["question"]
        assert example["twisted_question"] == variant["question"]
        assert example["original_extracted"] == example["expected_answer"] == variant["answer"]
        assert example["twisted_extracted"] == after["extracted_answer"] != variant["answer"]
        assert example["original_output"] == before["model_output"]
        assert example["twisted_output"] == after["model_output"]
    ids = [e["variant_id"] for e in result["examples"]]
    assert ids == sorted(ids)


def test_controls_and_unpassed_variants_are_never_used():
    records, validated = [], []
    for part in (tiny([(True, False)] * 2 + [(True, True)] * 8),
                 tiny([(True, False)] * 10, status="rejected"),
                 tiny([(True, False)] * 10, twist="spacing", control=True)):
        records += part[0]
        validated += part[1]
    result = pick_examples(records, validated, None, labelled(records, validated))
    assert [e["item_id"] for e in result["examples"]] == ["typos-passed-0", "typos-passed-1"]
    assert result["chosen_because"] == "no real drop found; showing the largest drop"


def test_a_real_drop_beats_a_larger_unclear_one():
    records, validated = [], []
    for part in (tiny([(True, False)] * 20 + [(True, True)] * 80),
                 tiny([(True, False)] * 2 + [(True, True)] * 2, twist="rare")):
        records += part[0]
        validated += part[1]
    result = pick_examples(records, validated, None, labelled(records, validated))
    assert result["group"] == {"twist": "typos", "strength": "1.0"}
    assert result["chosen_because"] == "largest real drop"


def test_items_are_optional(sample):
    records, validated, items, rows = sample
    with_items = pick_examples(records, validated, items, rows)["examples"]
    without = pick_examples(records, validated, None, rows)["examples"]
    assert without == [{**e, "original_question": None} for e in with_items]


def test_expected_answer_falls_back_to_items():
    records, validated = tiny([(True, False)])
    validated[0]["answer"] = None
    items = {"typos-passed-0": {"question": "q", "answer": "7"}}
    [example] = pick_examples(records, validated, items, labelled(records, validated))["examples"]
    assert example["expected_answer"] == "7"


@pytest.mark.parametrize("outcomes", [[], [(True, True)], [(False, True), (True, True)]])
def test_nothing_dropped(outcomes):
    records, validated = tiny(outcomes)
    result = pick_examples(records, validated, None, labelled(records, validated))
    assert result == {"group": None, "examples": []}


def test_group_without_pairs_is_skipped():
    records, validated = tiny([(True, None)])
    result = pick_examples(records, validated, None, labelled(records, validated))
    assert result == {"group": None, "examples": []}

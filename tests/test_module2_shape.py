"""Module 4 on the file shape Module 2 really writes: named strengths and stress tests."""

import json
from pathlib import Path

import pytest

from twisttest.analysis.io import read_jsonl
from twisttest.analysis.stats import analyze, strength_sort_key
from twisttest.report.build import build_report

FIXTURE = Path(__file__).parent / "fixtures" / "module2_sample.jsonl"
STRESS_TWISTS = ["irrelevant_distractor", "longer_context_framing"]


def record(item_id, variant_id, run, correct):
    return {"item_id": item_id, "variant_id": variant_id, "model": "m", "run": run,
            "kind": "original" if variant_id is None else "twisted", "correct": correct,
            "model_output": "Answer: 1", "extracted_answer": "1"}


@pytest.fixture
def module2():
    """The fixture as Module 3 would pass it on, with two original runs and one twisted run."""
    validated = [{**v, "validator_status": "passed", "validator_notes": ""} for v in read_jsonl(FIXTURE)]
    records = [record(item, None, run, True)
               for run in (1, 2) for item in sorted({v["item_id"] for v in validated})]
    records += [record(v["item_id"], v["variant_id"], 1, v["strength"] == "low") for v in validated]
    return records, validated


def report_for(folder, records, validated):
    for name, rows in (("records.jsonl", records), ("validated.jsonl", validated)):
        (folder / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return build_report(run_dir=folder)


def test_strength_sort_key():
    order = ["0.05", "0.2", "low", "medium", "high", "zzz"]
    assert sorted(reversed(order), key=strength_sort_key) == order
    assert sorted(["nan", "high", 10, "9", 0.5], key=strength_sort_key) == [0.5, "9", 10, "high", "nan"]


def test_analyze_handles_named_strengths(module2):
    rows = analyze(*module2)
    conversational = [r for r in rows if r["twist"] == "conversational"]
    assert [r["strength"] for r in conversational] == ["low", "medium", "high"]
    assert [r["n_pairs"] for r in conversational] == [2, 2, 2]
    assert {(r["family"], r["category"]) for r in conversational} == {("existing", "meaning_preserving")}


def test_named_and_numeric_strengths_mix(module2):
    records, validated = module2
    extra = {**validated[0], "variant_id": "numeric", "strength": 0.10}
    rows = analyze(records + [record(extra["item_id"], "numeric", 1, True)], validated + [extra])
    strengths = [r["strength"] for r in rows if r["twist"] == "conversational"]
    assert strengths == ["0.1", "low", "medium", "high"]


def test_stress_tests_are_in_holm(module2):
    rows = analyze(*module2)
    stress = [r for r in rows if r["family"] == "stress_test"]
    assert [r["twist"] for r in stress] == STRESS_TWISTS
    for row in stress:
        assert row["control"] is False and row["control_flag_from_generator"] is True
        assert row["p_holm"] is not None


def test_stress_tests_widen_the_holm_family():
    def group(twist, family, n_wrong):
        ids = [f"{twist}-{i}" for i in range(10)]
        return ([record(i, None, 1, True) for i in ids]
                + [record(i, f"v-{i}", 1, n >= n_wrong) for n, i in enumerate(ids)],
                [{"variant_id": f"v-{i}", "item_id": i, "twist": twist, "strength": "low",
                  "family": family, "control": family != "existing", "validator_status": "passed"}
                 for i in ids])

    plain, stress = group("a", "existing", 8), group("b", "stress_test", 7)
    control = group("c", "safe", 7)
    for other, factor in ((stress, 2), (control, 1)):
        rows = analyze(plain[0] + other[0], plain[1] + other[1])
        assert rows[0]["p_holm"] == pytest.approx(factor * rows[0]["p_mcnemar"])


def test_family_marks_a_stress_test_whatever_the_category(module2):
    records, validated = module2
    for variant in validated:
        if variant["family"] == "stress_test":
            variant["category"] = "other"
    assert not any(r["control"] for r in analyze(records, validated))


def test_category_alone_does_not_mark_a_stress_test(module2):
    # Only family decides: with family changed, a category "stress_test" row with
    # control true is a control.
    records, validated = module2
    for variant in validated:
        if variant["family"] == "stress_test":
            variant["family"] = "other"
    controls = [r for r in analyze(records, validated) if r["control"]]
    assert sorted({r["twist"] for r in controls}) == sorted(STRESS_TWISTS)


def test_group_mixing_controls_and_stress_tests_is_refused(module2):
    records, validated = module2
    [first, _] = [v for v in validated if v["twist"] == STRESS_TWISTS[0]]
    first.update(family="safe", category=None)
    with pytest.raises(ValueError, match="mixes controls"):
        analyze(records, validated)


def test_report_lists_stress_tests_as_twists(module2, tmp_path):
    records, validated = module2
    # A real control stays a control, and is not counted in the limitation.
    validated.append({**validated[0], "variant_id": "c", "twist": "spacing", "family": "safe",
                      "category": None, "control": True})
    records.append(record(validated[0]["item_id"], "c", 1, True))
    # A second strength of a stress test is still the same twist.
    stress = next(v for v in validated if v["family"] == "stress_test")
    validated.append({**stress, "variant_id": "s", "strength": "high"})

    report = report_for(tmp_path, records, validated)
    assert [r["twist"] for r in report["controls"]] == ["spacing"]
    assert [(r["family"], r["twist"], r["strength"]) for r in report["twists"]] == [
        ("existing", "conversational", "low"),
        ("existing", "conversational", "medium"),
        ("existing", "conversational", "high"),
        ("linguistic", "passive_voice", "medium"),
        ("numerical", "number_words", "medium"),
        ("stress_test", "irrelevant_distractor", "medium"),
        ("stress_test", "irrelevant_distractor", "high"),
        ("stress_test", "longer_context_framing", "high"),
        ("structural", "question_first", "low"),
    ]
    for row in report["twists"] + report["controls"]:
        assert {"family", "category", "control_flag_from_generator"} <= set(row)
    assert ("2 twist(s) marked as control by the generator were treated as stress tests "
            "(family stress_test).") in report["run_info"]["limitations"]


def test_no_stress_limitation_without_flagged_stress_tests(module2, tmp_path):
    records, validated = module2
    for variant in validated:
        variant["control"] = False
    limitations = report_for(tmp_path, records, validated)["run_info"]["limitations"]
    assert not any("stress tests" in text for text in limitations)

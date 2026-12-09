"""Comprehensive unit and integration tests for Module 3 (Variant Validator)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from twisttest.checks.audit import record_human_decision, select_for_manual_review
from twisttest.checks.llm_validator import LLMValidator
from twisttest.checks.schema import ValidatedVariant, read_jsonl, write_jsonl
from twisttest.checks.validate import validate_variants


def _orig_item(item_id: str = "item-1", question: str | None = None) -> dict:
    return {
        "item_id": item_id,
        "benchmark": "gsm8k",
        "question": question
        or "Janet has 16 eggs. She eats three for breakfast and sells the remainder for $2 each. How much does she make?",
        "answer": "26",
    }


def _variant(
    variant_id: str = "v-1",
    item_id: str = "item-1",
    question: str | None = None,
    *,
    twist: str = "conversational",
    family: str = "linguistic",
    category: str = "meaning_preserving",
    control: bool = False,
) -> dict:
    return {
        "variant_id": variant_id,
        "item_id": item_id,
        "twist": twist,
        "family": family,
        "category": category,
        "strength": "low",
        "seed": 42,
        "control": control,
        "question": question
        or "Here is a quick math puzzle: Janet has 16 eggs. She eats three for breakfast and sells the remainder for $2 each. How much does she make?",
        "answer": "26",
        "answer_changed": False,
    }


def _run_single(tmp_path: Path, orig: dict | None, var_records: list[dict | str], **kwargs) -> list[dict]:
    items_path = tmp_path / "items.jsonl"
    variants_path = tmp_path / "variants.jsonl"
    output_path = tmp_path / "validated.jsonl"

    write_jsonl(items_path, [orig] if orig is not None else [])
    with variants_path.open("w", encoding="utf-8") as f:
        for r in var_records:
            f.write(r + "\n" if isinstance(r, str) else json.dumps(r) + "\n")

    validate_variants(items_path, variants_path, output_path, **kwargs)
    return read_jsonl(output_path)


def test_1_harmless_paraphrase_passes(tmp_path: Path) -> None:
    res = _run_single(tmp_path, _orig_item(), [_variant()])
    assert len(res) == 1
    assert res[0]["status"] == "passed"
    ValidatedVariant.from_dict(res[0])


def test_2_number_change_rejected(tmp_path: Path) -> None:
    v = _variant(
        question="Janet has 18 eggs. She eats three for breakfast and sells the remainder for $2 each. How much does she make?"
    )
    res = _run_single(tmp_path, _orig_item(), [v])
    assert res[0]["status"] == "rejected"


def test_3_meaningful_name_change_flagged(tmp_path: Path) -> None:
    orig = _orig_item(
        question="Toulouse has twice as many sheep as Charleston. Charleston has 20 sheep. How many sheep do they have?"
    )
    v = _variant(
        question="Toulouse has twice as many sheep as Seattle. Seattle has 20 sheep. How many sheep do they have?"
    )
    res = _run_single(tmp_path, orig, [v])
    assert res[0]["status"] == "flagged"
    assert res[0]["requires_human_review"] is True


def test_4_relationship_change_rejected(tmp_path: Path) -> None:
    orig = _orig_item(
        question="Toulouse has twice as many sheep as Charleston. Charleston has 20 sheep. How many sheep do they have?"
    )
    v = _variant(
        question="Toulouse has half as many sheep as Charleston. Charleston has 20 sheep. How many sheep do they have?"
    )
    res = _run_single(tmp_path, orig, [v])
    assert res[0]["status"] == "rejected"


def test_5_math_operation_change_rejected(tmp_path: Path) -> None:
    v = _variant(
        question="Janet has 16 eggs. She eats three for breakfast and sells them for $2 each. How much does she make?"
    )
    res = _run_single(tmp_path, _orig_item(), [v])
    assert res[0]["status"] == "rejected"


def test_6_final_question_change_rejected(tmp_path: Path) -> None:
    v = _variant(
        question="Janet has 16 eggs. She eats three for breakfast and sells the remainder for $2 each. How many eggs are left?"
    )
    res = _run_single(tmp_path, _orig_item(), [v])
    assert res[0]["status"] == "rejected"


def test_7_formatting_only_transformation_passes(tmp_path: Path) -> None:
    v = _variant(
        twist="currency_unit_formatting",
        family="numerical",
        question="Janet has 16 eggs. She eats 3 for breakfast and sells the remainder for 2 dollars each. How much does she make?",
    )
    res = _run_single(tmp_path, _orig_item(), [v])
    assert res[0]["status"] == "passed"


def test_8_structural_transformation_passes(tmp_path: Path) -> None:
    v = _variant(
        twist="paragraph_to_bullets",
        family="structural",
        question="- Janet has 16 eggs.\n- She eats three for breakfast and sells the remainder for $2 each.\n- How much does she make?",
    )
    res = _run_single(tmp_path, _orig_item(), [v])
    assert res[0]["status"] == "passed"


def test_9_valid_stress_test_passes(tmp_path: Path) -> None:
    v = _variant(
        twist="irrelevant_distractor",
        family="stress_test",
        category="stress_test",
        control=True,
        question="The weather was sunny and calm. Janet has 16 eggs. She eats three for breakfast and sells the remainder for $2 each. How much does she make?",
    )
    res = _run_single(tmp_path, _orig_item(), [v])
    assert res[0]["status"] == "passed"


def test_10_stress_test_changing_math_rejected(tmp_path: Path) -> None:
    v = _variant(
        twist="irrelevant_distractor",
        family="stress_test",
        category="stress_test",
        control=True,
        question="She also found 5 more eggs. Janet has 16 eggs. She eats three for breakfast and sells the remainder for $2 each. How much does she make?",
    )
    res = _run_single(tmp_path, _orig_item(), [v])
    assert res[0]["status"] == "rejected"


def test_11_missing_original_question_unverified(tmp_path: Path) -> None:
    res = _run_single(tmp_path, None, [_variant(item_id="missing-id")])
    assert res[0]["status"] == "unverified"


def test_12_missing_required_fields_rejected(tmp_path: Path) -> None:
    bad = {"variant_id": "v-bad", "item_id": "item-1"}
    res = _run_single(tmp_path, _orig_item(), [bad])
    assert res[0]["status"] == "rejected"


def test_13_duplicate_variant_id_rejected(tmp_path: Path) -> None:
    v1 = _variant(variant_id="dup-1")
    v2 = _variant(variant_id="dup-1")
    res = _run_single(tmp_path, _orig_item(), [v1, v2])
    assert len(res) == 2
    assert res[0]["status"] == "passed"
    assert res[1]["status"] == "rejected"
    assert "Duplicate" in res[1]["validation_reason"]


def test_14_invalid_jsonl_record_rejected(tmp_path: Path) -> None:
    res = _run_single(tmp_path, _orig_item(), ["{not valid json"])
    assert len(res) == 1
    assert res[0]["status"] == "rejected"
    assert "Invalid JSONL" in res[0]["validation_reason"]


def test_15_llm_unavailable_or_invalid_response_unverified(tmp_path: Path) -> None:
    def failing_client(model: str, prompt: str) -> str:
        raise TimeoutError("API timeout")

    validator = LLMValidator(model="gemini-2.5-flash", eval_model="gemini-4-hydrogen", client_fn=failing_client)
    res = _run_single(tmp_path, _orig_item(), [_variant()], llm_validator=validator)
    assert res[0]["status"] == "unverified"


def test_llm_cannot_match_eval_model() -> None:
    with pytest.raises(ValueError, match="must be different"):
        LLMValidator(model="gemini-4-hydrogen", eval_model="gemini-4-hydrogen")


def test_determinism_and_manual_audit(tmp_path: Path) -> None:
    items_path = tmp_path / "items.jsonl"
    variants_path = tmp_path / "variants.jsonl"
    out1 = tmp_path / "val1.jsonl"
    out2 = tmp_path / "val2.jsonl"

    write_jsonl(items_path, [_orig_item()])
    variants = [_variant(variant_id=f"v-{i}", twist=f"twist-{i % 3}") for i in range(40)]
    write_jsonl(variants_path, variants)

    validate_variants(items_path, variants_path, out1)
    validate_variants(items_path, variants_path, out2)
    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")

    audit_path = tmp_path / "audit.jsonl"
    selected = select_for_manual_review(out1, audit_path, sample_size=30, seed=42)
    assert len(selected) == 30
    assert len({r["variant_id"] for r in selected}) == 30
    assert record_human_decision(audit_path, selected[0]["variant_id"], "approved", "Looks good")
    updated = read_jsonl(audit_path)
    assert updated[0]["human_decision"] == "approved"
    assert updated[0]["human_comments"] == "Looks good"


def test_regression_percentage_decimal_and_fraction(tmp_path: Path) -> None:
    orig = _orig_item(question="Kylar gets 60% off and pays 1/2 of the fee. How much does he pay?")
    v = _variant(
        twist="percentage_vs_decimal",
        family="numerical",
        question="Kylar gets 0.6 off and pays 0.5 of the fee. How much does he pay?",
    )
    res = _run_single(tmp_path, orig, [v])
    assert res[0]["status"] == "passed"


def test_regression_changed_percentage_rejected(tmp_path: Path) -> None:
    orig = _orig_item(question="Kylar gets 60% off. How much does he pay?")
    v = _variant(question="Kylar gets 50% off. How much does he pay?")
    res = _run_single(tmp_path, orig, [v])
    assert res[0]["status"] == "rejected"


def test_regression_structural_numbered_facts_passes(tmp_path: Path) -> None:
    orig = _orig_item(question="Janet has 16 eggs. She eats 3.  How many are left?")
    v = _variant(
        twist="paragraph_to_numbered_facts",
        family="structural",
        question="1. Janet has 16 eggs.\n2. She eats 3.\n3. What is the number of eggs left?",
    )
    res = _run_single(tmp_path, orig, [v])
    assert res[0]["status"] == "passed"


# --- pipeline: numeric strength, answer key, control is not a stress test -------------


def test_numeric_strength_from_module2_is_accepted(tmp_path: Path) -> None:
    variants = []
    for i, strength in enumerate((0.05, 0.1, 0.2, 0.3, 1.0)):
        v = _variant(variant_id=f"v-{i}")
        v["strength"] = strength
        variants.append(v)
    res = _run_single(tmp_path, _orig_item(), variants)
    assert [r["status"] for r in res] == ["passed"] * 5
    assert [r["strength"] for r in res] == [0.05, 0.1, 0.2, 0.3, 1.0]
    for r in res:
        ValidatedVariant.from_dict(r)


def test_bool_strength_is_rejected_as_schema_error(tmp_path: Path) -> None:
    v = _variant()
    v["strength"] = True
    res = _run_single(tmp_path, _orig_item(), [v])
    assert res[0]["status"] == "rejected"
    assert "strength" in res[0]["validator_notes"]


def test_answer_key_unchanged_flag_but_different_answer_rejected(tmp_path: Path) -> None:
    v = _variant()
    v["answer"] = "27"  # original is "26", answer_changed false
    res = _run_single(tmp_path, _orig_item(), [v])
    assert res[0]["status"] == "rejected"
    assert "Answer-key rule: answer_changed is false" in res[0]["validator_notes"]


def test_answer_key_changed_flag_but_same_answer_rejected(tmp_path: Path) -> None:
    v = _variant()
    v["answer_changed"] = True  # but the answer is still "26"
    res = _run_single(tmp_path, _orig_item(), [v])
    assert res[0]["status"] == "rejected"
    assert "Answer-key rule: answer_changed is true" in res[0]["validator_notes"]


def test_answer_key_compares_numbers(tmp_path: Path) -> None:
    v = _variant()
    v["answer"] = "26.0"
    res = _run_single(tmp_path, _orig_item(), [v])
    assert res[0]["status"] == "passed"


def test_answer_key_consistent_changed_answer_is_not_rejected_by_the_key_rule(tmp_path: Path) -> None:
    v = _variant()
    v["answer_changed"] = True
    v["answer"] = "30"
    res = _run_single(tmp_path, _orig_item(), [v])
    assert "Answer-key rule" not in res[0]["validator_notes"]


def test_control_variant_is_not_mapped_to_stress_test(tmp_path: Path) -> None:
    v = _variant(twist="spacing", family="safe", control=True)
    del v["category"]
    v["question"] = _orig_item()["question"].replace(". ", ".  ")
    res = _run_single(tmp_path, _orig_item(), [v])
    assert res[0]["status"] == "passed"
    assert res[0]["control"] is True
    assert res[0]["category"] != "stress_test"



def test_casing_twist_keeps_names_and_passes(tmp_path: Path) -> None:
    orig = _orig_item(question="Every day, Wendi feeds her 20 chickens. How many chickens does Wendi have?")
    v = _variant(twist="casing", family="safe", control=True, question=orig["question"].lower())
    del v["category"]
    res = _run_single(tmp_path, orig, [v])
    assert res[0]["status"] == "passed"


def test_name_replaced_is_still_flagged(tmp_path: Path) -> None:
    orig = _orig_item(question="Every day, Wendi feeds her 20 chickens. How many chickens does Wendi have?")
    v = _variant(question=orig["question"].replace("Wendi", "Helen"))
    res = _run_single(tmp_path, orig, [v])
    assert res[0]["status"] == "flagged"


def test_rename_person_valid_rename_passes(tmp_path: Path) -> None:
    orig = _orig_item(question="Every day, Wendi feeds her 20 chickens. How many chickens does Wendi have?")
    v = _variant(twist="rename_person", family="safe", control=True,
                 question=orig["question"].replace("Wendi", "Helen"))
    del v["category"]
    res = _run_single(tmp_path, orig, [v])
    assert res[0]["status"] == "passed"
    assert res[0]["rule_check"]["details"]["removed_names"] == ["Wendi"]
    assert res[0]["rule_check"]["details"]["added_names"] == ["Helen"]


def test_rename_person_with_nothing_renamed_is_flagged(tmp_path: Path) -> None:
    orig = _orig_item(question="Every day, Wendi feeds her 20 chickens. How many chickens does Wendi have?")
    v = _variant(twist="rename_person", family="safe", control=True,
                 question=orig["question"].replace("20 chickens.", "20  chickens."))
    del v["category"]
    res = _run_single(tmp_path, orig, [v])
    assert res[0]["status"] == "flagged"
    assert "rename_person check failed: no name of the original was removed" in res[0]["validator_notes"]


def test_rename_person_name_removed_without_new_name_is_flagged(tmp_path: Path) -> None:
    orig = _orig_item(question="Every day, Wendi feeds her 20 chickens. How many chickens does Wendi have?")
    v = _variant(twist="rename_person", family="safe", control=True,
                 question=orig["question"].replace("Wendi", "she"))
    del v["category"]
    res = _run_single(tmp_path, orig, [v])
    assert res[0]["status"] == "flagged"
    assert "no new name appears" in res[0]["validator_notes"]

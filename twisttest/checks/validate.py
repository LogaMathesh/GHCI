"""Main validation pipeline and CLI for Module 3 (Variant Validator)."""

from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
from dataclasses import asdict
from pathlib import Path
from typing import Any

from twisttest.checks.llm_validator import LLMValidator
from twisttest.checks.rules import run_rule_checks
from twisttest.checks.schema import (
    ValidatedVariant,
    load_original_items,
    read_variants_with_errors,
    safe_get_str,
    write_jsonl,
)

DEFAULT_ITEMS_PATH = Path("data/items.jsonl")
DEFAULT_VARIANTS_PATH = Path("data/variants_v2.jsonl")
DEFAULT_OUTPUT_PATH = Path("data/validated.jsonl")


def _build_output_record(
    *,
    variant_id: str,
    item_id: str,
    twist: str,
    family: str,
    strength: str | float,
    seed: int,
    control: bool,
    question: str,
    answer: str,
    answer_changed: bool,
    category: str,
    status: str,
    reason: str,
    rule_check: dict[str, Any] | None,
    llm_check: dict[str, Any] | None,
    requires_human_review: bool,
) -> dict[str, Any]:
    """Build a record conforming to ``ValidatedVariant`` plus audit metadata."""
    contract_obj = ValidatedVariant(
        variant_id=variant_id,
        item_id=item_id,
        twist=twist,
        family=family,
        strength=strength,
        seed=seed,
        control=control,
        question=question,
        answer=answer,
        answer_changed=answer_changed,
        validator_status=status,
        validator_notes=reason,
    )
    record = contract_obj.to_dict()
    record.update(
        {
            "category": category,
            "status": status,
            "validation_reason": reason,
            "rule_check": rule_check,
            "llm_check": llm_check,
            "requires_human_review": requires_human_review,
        }
    )
    return record


def _raw_strength(raw: dict[str, Any] | None) -> str | float:
    """Strength of an invalid record as written, if it is a number or a string."""
    value = raw.get("strength") if isinstance(raw, dict) else None
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return "unknown"
    return value


def _same_answer(a: str, b: str) -> bool:
    """Answers are equal as numbers when both are numbers ("18" == "18.0"), else as text."""
    try:
        return Decimal(a.strip().replace(",", "")) == Decimal(b.strip().replace(",", ""))
    except InvalidOperation:
        return a.strip() == b.strip()


def check_answer_key(original_answer: str, variant_answer: str, answer_changed: bool) -> str | None:
    """None if the answer key is consistent with answer_changed, else the broken rule."""
    same = _same_answer(original_answer, variant_answer)
    if not answer_changed and not same:
        return (
            "Answer-key rule: answer_changed is false, so the variant answer must equal the "
            f"original answer, but variant answer is '{variant_answer}' and original answer is "
            f"'{original_answer}'."
        )
    if answer_changed and same:
        return (
            "Answer-key rule: answer_changed is true, so the variant answer must differ from the "
            f"original answer, but both are '{original_answer}'."
        )
    return None


def validate_variants(
    items_path: str | Path = DEFAULT_ITEMS_PATH,
    variants_path: str | Path = DEFAULT_VARIANTS_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    *,
    use_llm: bool = False,
    llm_validator: LLMValidator | None = None,
) -> dict[str, Any]:
    """Validate all variants in ``variants_path`` against ``items_path``.

    Writes ``output_path`` and returns summary counts.
    """
    originals = load_original_items(items_path)
    raw_records = read_variants_with_errors(variants_path)

    validator = llm_validator or (LLMValidator() if use_llm else None)
    output_records: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    invalid_or_duplicate = 0

    for rec in raw_records:
        raw = rec.raw_data
        # 1. Schema / JSONL / Duplicate errors
        if rec.error is not None or rec.variant is None:
            invalid_or_duplicate += 1
            status = "rejected"
            counts[status] += 1
            output_records.append(
                _build_output_record(
                    variant_id=safe_get_str(raw, "variant_id", f"invalid-line-{rec.line_number}"),
                    item_id=safe_get_str(raw, "item_id", "unknown"),
                    twist=safe_get_str(raw, "twist", "unknown"),
                    family=safe_get_str(raw, "family", "unknown"),
                    strength=_raw_strength(raw),
                    seed=raw.get("seed", 0) if isinstance(raw, dict) and isinstance(raw.get("seed"), int) else 0,
                    control=bool(raw.get("control", False)) if isinstance(raw, dict) else False,
                    question=safe_get_str(raw, "question", ""),
                    answer=safe_get_str(raw, "answer", ""),
                    answer_changed=bool(raw.get("answer_changed", False)) if isinstance(raw, dict) else False,
                    category=safe_get_str(raw, "category", "unknown"),
                    status=status,
                    reason=rec.error or "Invalid variant record.",
                    rule_check=None,
                    llm_check=None,
                    requires_human_review=False,
                )
            )
            continue

        v = rec.variant
        # The category is taken from the variant as written; it is never derived from
        # ``control``. ``control`` itself is copied unchanged from the variant.
        category = safe_get_str(raw, "category", "meaning_preserving")

        # 2. Missing original question -> unverified
        orig = originals.get(v.item_id)
        if orig is None:
            status = "unverified"
            counts[status] += 1
            output_records.append(
                _build_output_record(
                    variant_id=v.variant_id,
                    item_id=v.item_id,
                    twist=v.twist,
                    family=v.family,
                    strength=v.strength,
                    seed=v.seed,
                    control=v.control,
                    question=v.question,
                    answer=v.answer,
                    answer_changed=v.answer_changed,
                    category=category,
                    status=status,
                    reason=f"Missing original question for item_id '{v.item_id}'.",
                    rule_check=None,
                    llm_check=None,
                    requires_human_review=True,
                )
            )
            continue

        # 3. Answer key must match answer_changed
        answer_problem = check_answer_key(orig.answer, v.answer, v.answer_changed)
        if answer_problem is not None:
            status = "rejected"
            counts[status] += 1
            output_records.append(
                _build_output_record(
                    variant_id=v.variant_id,
                    item_id=v.item_id,
                    twist=v.twist,
                    family=v.family,
                    strength=v.strength,
                    seed=v.seed,
                    control=v.control,
                    question=v.question,
                    answer=v.answer,
                    answer_changed=v.answer_changed,
                    category=category,
                    status=status,
                    reason=answer_problem,
                    rule_check=None,
                    llm_check=None,
                    requires_human_review=False,
                )
            )
            continue

        # 4. Rule-based checks. Stress-test handling only when the variant itself says so
        # (family or category "stress_test"), never because it is a control.
        is_stress = category == "stress_test" or v.family == "stress_test"
        rule_res = run_rule_checks(orig.question, v.question, is_stress_test=is_stress)
        rule_dict = asdict(rule_res)

        llm_dict: dict[str, Any] | None = None
        status = rule_res.status
        reason = rule_res.reason
        requires_review = status == "flagged"

        # 5. Optional LLM check (only if not already rejected by rules)
        if validator is not None and status != "rejected":
            llm_res = validator.check(orig.question, v.question)
            llm_dict = asdict(llm_res)
            if not llm_res.available:
                status = "unverified"
                reason = f"{rule_res.reason} | {llm_res.reason}"
                requires_review = True
            elif llm_res.equivalent is False:
                status = "flagged" if rule_res.passed else "rejected"
                reason = f"LLM validator flagged semantic difference: {llm_res.reason}"
                requires_review = True

        counts[status] += 1
        output_records.append(
            _build_output_record(
                variant_id=v.variant_id,
                item_id=v.item_id,
                twist=v.twist,
                family=v.family,
                strength=v.strength,
                seed=v.seed,
                control=v.control,
                question=v.question,
                answer=v.answer,
                answer_changed=v.answer_changed,
                category=category,
                status=status,
                reason=reason,
                rule_check=rule_dict,
                llm_check=llm_dict,
                requires_human_review=requires_review,
            )
        )

    write_jsonl(output_path, output_records)
    return {
        "total_read": len(raw_records),
        "passed": counts["passed"],
        "flagged": counts["flagged"],
        "rejected": counts["rejected"],
        "unverified": counts["unverified"],
        "invalid_or_duplicate": invalid_or_duplicate,
        "output_path": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Module 3: Variant Validator")
    parser.add_argument("--items", type=Path, default=DEFAULT_ITEMS_PATH)
    parser.add_argument("--variants", type=Path, default=DEFAULT_VARIANTS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--use-llm", action="store_true", help="Enable independent LLM validation.")
    args = parser.parse_args()

    summary = validate_variants(
        args.items,
        args.variants,
        args.output,
        use_llm=args.use_llm,
    )
    print("Validation complete:", summary)


if __name__ == "__main__":
    main()

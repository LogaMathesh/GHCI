"""Example failures: questions the model got right until they were twisted."""

from __future__ import annotations

import random

from twisttest.analysis.labels import REAL_DROP
from twisttest.analysis.stats import paired_records


def _choose_row(rows: list[dict]) -> tuple[dict | None, str | None]:
    dropped = [r for r in rows if not r["control"] and r["drop"] is not None and r["drop"] > 0]
    real = [r for r in dropped if r["label"] == REAL_DROP]
    if real:
        return max(real, key=lambda r: r["drop"]), "largest real drop"
    if dropped:
        reason = "no real drop found; showing the largest drop"
        return max(dropped, key=lambda r: r["drop"]), reason
    return None, None


def pick_examples(
    records: list[dict],
    validated: list[dict],
    items: dict[str, dict] | None,
    rows: list[dict],
    k: int = 5,
    seed: int = 42,
) -> dict:
    """Up to k right-to-wrong pairs from the twist group with the largest drop.

    rows are the analyze() rows with "label" already added. items maps item_id
    to {question, answer}, or is None when that file is missing. The same input
    and seed always give the same examples.
    """
    row, chosen_because = _choose_row(rows)
    if row is None:
        return {"group": None, "examples": []}

    def order(pair: tuple[dict, dict, dict]) -> tuple:
        _, twisted, _ = pair
        return twisted["variant_id"], twisted["run"]

    pairs = paired_records(records, validated)[row["twist"], row["strength"]]
    candidates = sorted(
        (pair for pair in pairs if pair[0]["correct"] and not pair[1]["correct"]), key=order
    )
    chosen = random.Random(seed).sample(candidates, min(k, len(candidates)))

    examples = []
    for original, twisted, variant in sorted(chosen, key=order):
        item = (items or {}).get(twisted["item_id"], {})
        answer = variant.get("answer")
        examples.append(
            {
                "item_id": twisted["item_id"],
                "variant_id": twisted["variant_id"],
                "twist": row["twist"],
                "strength": row["strength"],
                "run": twisted["run"],
                "original_question": item.get("question"),
                "twisted_question": variant.get("question"),
                "expected_answer": item.get("answer") if answer is None else answer,
                "original_output": original.get("model_output"),
                "original_extracted": original.get("extracted_answer"),
                "twisted_output": twisted.get("model_output"),
                "twisted_extracted": twisted.get("extracted_answer"),
            }
        )
    return {
        "group": {"twist": row["twist"], "strength": row["strength"]},
        "chosen_because": chosen_because,
        "examples": examples,
    }

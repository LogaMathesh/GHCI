"""Combine what code measured and what the judge saw into one verdict per output.

Each check is "pass", "fail", "review" (undecided) or "n/a" (nothing to check).
- An output is usable only if every check that applies passed.
- One failed check makes it a failure, whatever the others say.
- Otherwise any undecided check makes the whole output undecided: it is counted
  separately, never as a pass.

When code and judge disagree:
- Preservation: a failure measured by code stands, because an AI often overlooks a
  changed letter. A pass that the judge disputes needs review.
- Accuracy: either way it needs review, because object counting makes mistakes too.
"""

from __future__ import annotations

from twisttest.image.accuracy import Accuracy
from twisttest.image.judge import DEFECTS
from twisttest.image.preserve import Preservation

CHECKS = ("preservation", "accuracy", "instruction", "quality")
PASS, FAIL, REVIEW, NOT_APPLICABLE = "pass", "fail", "review", "n/a"


def _check(status: str, by: str, reasons: list[str] | None = None) -> dict:
    return {"status": status, "by": by, "reasons": reasons or []}


def _said(answers: dict, name: str) -> tuple[str, str]:
    entry = answers.get(name, {"answer": "unsure", "why": ""})
    return entry["answer"], entry["why"]


def _worst(results: list[tuple[str, str]], by: str) -> dict:
    """The combined check for several (status, reason) results."""
    for status in (FAIL, REVIEW):
        reasons = [reason for found, reason in results if found == status and reason]
        if any(found == status for found, _ in results):
            return _check(status, by, reasons)
    return _check(PASS, by)


def _preservation(measured: Preservation, answers: dict) -> dict:
    asked = [name for name in ("product_same", "label_same") if name in answers]
    named = {"product_same": "product", "label_same": "label"}
    seen = []
    for name in asked:
        answer, why = _said(answers, name)
        status = {"yes": PASS, "no": FAIL}.get(answer, REVIEW)
        seen.append((status, f"{named[name]}: {why or answer}"))
    if measured.status == FAIL:
        return _check(FAIL, "code", measured.reasons)
    if measured.status == PASS:
        disputed = [reason for status, reason in seen if status == FAIL]
        if disputed:
            return _check(REVIEW, "both", [f"code found no change, but the judge says {r}" for r in disputed])
        return _check(PASS, "code")
    return _worst(seen, "judge") if seen else _check(REVIEW, "none", measured.reasons)


def _accuracy(measured: Accuracy, answers: dict) -> dict:
    if not measured.demands:
        return _check(NOT_APPLICABLE, "none")
    results, by = [], "both"
    for demand in measured.demands:
        answer, why = _said(answers, demand.name)
        seen = {"yes": PASS, "no": FAIL}.get(answer)
        if demand.status is None:
            by = "judge"
            results.append((seen or REVIEW, why or demand.reason))
        elif seen is None or seen == demand.status:
            results.append((demand.status, demand.reason))
        else:
            results.append((REVIEW, f"code: {demand.reason or 'correct'}; judge: {why or answer}"))
    return _worst(results, by)


def judge_output(measured: Preservation, accuracy: Accuracy, answers: dict) -> dict[str, dict]:
    instruction = []
    for name in (n for n in answers if n.startswith("instruction_")):
        answer, why = _said(answers, name)
        instruction.append(({"yes": PASS, "no": FAIL}.get(answer, REVIEW), why or answer))
    quality = []
    for name in DEFECTS:
        answer, why = _said(answers, name)
        quality.append(({"no": PASS, "yes": FAIL}.get(answer, REVIEW), why or name[7:]))
    return {
        "preservation": _preservation(measured, answers), "accuracy": _accuracy(accuracy, answers),
        "instruction": _worst(instruction, "judge") if instruction else _check(REVIEW, "none"),
        "quality": _worst(quality, "judge"),
    }


def usable(checks: dict[str, dict]) -> bool | None:
    """True, False, or None when undecided."""
    statuses = {check["status"] for check in checks.values()}
    return False if FAIL in statuses else None if REVIEW in statuses else True

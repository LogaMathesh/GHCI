"""Reproducible 30-variant manual review selection and decision recording."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from twisttest.checks.schema import read_jsonl, write_jsonl

DEFAULT_VALIDATED_PATH = Path("data/validated.jsonl")
DEFAULT_AUDIT_PATH = Path("data/manual_review_30.jsonl")


def select_for_manual_review(
    validated_path: str | Path = DEFAULT_VALIDATED_PATH,
    output_path: str | Path = DEFAULT_AUDIT_PATH,
    *,
    sample_size: int = 30,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically select up to ``sample_size`` unique variants for human review.

    Stratifies across validation statuses and transformation types (``twist``).
    """
    records = read_jsonl(validated_path)
    if not records:
        write_jsonl(output_path, [])
        return []

    rng = random.Random(seed)
    by_stratum: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        status = str(rec.get("status") or rec.get("validator_status", "unknown"))
        twist = str(rec.get("twist", "unknown"))
        by_stratum[(status, twist)].append(rec)

    strata_keys = sorted(by_stratum.keys())
    for key in strata_keys:
        rng.shuffle(by_stratum[key])

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # Round-robin across strata so all statuses and twist types are represented
    while len(selected) < min(sample_size, len(records)):
        added_in_round = False
        for key in strata_keys:
            if len(selected) >= sample_size:
                break
            bucket = by_stratum[key]
            while bucket:
                candidate = bucket.pop()
                vid = str(candidate.get("variant_id", ""))
                if vid not in seen_ids:
                    seen_ids.add(vid)
                    audit_rec = dict(candidate)
                    audit_rec.setdefault("human_decision", None)
                    audit_rec.setdefault("human_comments", "")
                    selected.append(audit_rec)
                    added_in_round = True
                    break
        if not added_in_round:
            break

    write_jsonl(output_path, selected)
    return selected


def record_human_decision(
    audit_path: str | Path,
    variant_id: str,
    decision: str,
    comments: str = "",
) -> bool:
    """Record a human reviewer's decision and comments for a variant in ``audit_path``."""
    records = read_jsonl(audit_path)
    updated = False
    for rec in records:
        if rec.get("variant_id") == variant_id:
            rec["human_decision"] = decision
            rec["human_comments"] = comments
            updated = True
            break
    if updated:
        write_jsonl(audit_path, records)
    return updated

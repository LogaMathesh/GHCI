"""Paired statistics: how much accuracy drops under each twist.

Plain functions over lists of dicts (the rows of records.jsonl and
validated.jsonl). No web code and no model calls.

Caveat the report must state: if several twisted runs exist, pairs from
different runs share the same items and are not independent, so the pooled
McNemar p-value (and the drop interval) is slightly optimistic.
"""

from __future__ import annotations

from math import isfinite, sqrt

from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

ALPHA = 0.05
Z_95 = 1.96
STRESS_TEST = "stress_test"
NAMED_STRENGTHS = ("low", "medium", "high")


def strength_sort_key(strength: str | float) -> tuple:
    """Sort numbers first by value, then low < medium < high, then the rest by name."""
    text = str(strength)
    if text in NAMED_STRENGTHS:
        return 1, NAMED_STRENGTHS.index(text), text
    try:
        value = float(text)
    except ValueError:
        return 2, 0, text
    return (0, value, text) if isfinite(value) else (2, 0, text)


def is_control(variant: dict) -> bool:
    """Whether a variant is a real control: a twist that must change nothing.

    A row with family "stress_test" is never a control, even with control true:
    stress tests do change the question and are tested like any other twist.
    Only the family decides this; a "category" field is not consulted.
    """
    return variant["control"] is True and variant.get("family") != STRESS_TEST


def run_info(records: list[dict]) -> dict:
    """Number of distinct run values among the original and twisted records."""
    runs = {
        kind: {r["run"] for r in records if r["kind"] == kind}
        for kind in ("original", "twisted")
    }
    return {
        "n_original_runs": len(runs["original"]),
        "n_twisted_runs": len(runs["twisted"]),
    }


def index_originals(records: list[dict]) -> dict[tuple, dict]:
    """Original records by (item_id, run). Raises ValueError on a duplicate."""
    originals: dict[tuple, dict] = {}
    for record in records:
        if record["kind"] != "original":
            continue
        key = (record["item_id"], record["run"])
        if key in originals:
            raise ValueError(f"duplicate original record for item {key[0]!r}, run {key[1]!r}")
        originals[key] = record
    return originals


def _match_records(records: list[dict], validated: list[dict]) -> tuple[dict, dict]:
    """The pairing behind pair_records() and paired_records().

    Same as pair_records(), except that each entry of a group's pairs is the
    (original record, twisted record, variant) itself.
    """
    models = {record["model"] for record in records}
    if len(models) > 1:
        raise ValueError(f"records mix several models, analyze one at a time: {sorted(models)}")

    originals = index_originals(records)

    groups: dict[tuple[str, str], dict] = {}
    variants: dict[str, dict] = {}
    for variant in validated:
        if variant["variant_id"] in variants:
            raise ValueError(f"duplicate variant {variant['variant_id']!r}")
        variants[variant["variant_id"]] = variant
        key = (variant["twist"], str(variant["strength"]))
        group = groups.setdefault(
            key,
            {
                "twist": key[0],
                "strength": key[1],
                "family": variant.get("family"),
                "category": variant.get("category"),
                "control": is_control(variant),
                "control_flag_from_generator": False,
                "pairs": [],
                "n_excluded_null": 0,
                "n_unmatched": 0,
                "n_skipped_not_passed": 0,
            },
        )
        if is_control(variant) != group["control"]:
            raise ValueError(f"twist {key[0]!r}, strength {key[1]!r} mixes controls and non-controls")
        if variant["control"] is True:
            group["control_flag_from_generator"] = True
        if variant["validator_status"] != "passed":
            group["n_skipped_not_passed"] += 1

    n_unknown_variant = 0
    seen: set[tuple] = set()
    for record in records:
        if record["kind"] != "twisted":
            continue
        record_key = (record["variant_id"], record["run"])
        if record_key in seen:
            raise ValueError(
                f"duplicate twisted record for variant {record_key[0]!r}, run {record_key[1]!r}"
            )
        seen.add(record_key)

        variant = variants.get(record["variant_id"])
        if variant is None:
            n_unknown_variant += 1
            continue
        if variant["validator_status"] != "passed":
            continue
        group = groups[(variant["twist"], str(variant["strength"]))]
        original = originals.get((record["item_id"], record["run"]))
        if original is None:
            group["n_unmatched"] += 1
        elif original["correct"] is None or record["correct"] is None:
            group["n_excluded_null"] += 1
        else:
            group["pairs"].append((original, record, variant))

    counters = {
        name: sum(group[name] for group in groups.values())
        for name in ("n_excluded_null", "n_unmatched", "n_skipped_not_passed")
    }
    counters["n_unknown_variant"] = n_unknown_variant
    counters.update(run_info(records))
    return groups, counters


def pair_records(records: list[dict], validated: list[dict]) -> tuple[dict, dict]:
    """Pair twisted records with originals of the same item_id and the same run.

    Returns (groups, counters). groups maps (twist, strength) to a dict with
    twist, strength, family, category, control, control_flag_from_generator,
    pairs (a list of (original_correct, twisted_correct) booleans),
    n_excluded_null, n_unmatched and n_skipped_not_passed. strength is kept as
    a string. control follows is_control(), so it is False for stress tests
    even when the generator's own flag is True.

    Only variants whose validator_status is "passed" are used.
    n_skipped_not_passed counts variants; n_excluded_null and n_unmatched count
    twisted records. A record with no original for its run is unmatched, even
    if its own answer is null.

    counters holds the totals of those three counts, n_unknown_variant (twisted
    records whose variant_id is not in validated) and the run_info() counts.

    Raises ValueError if the input mixes models, repeats a record or variant,
    or mixes controls and non-controls in one group, because the result would
    then be ambiguous.
    """
    groups, counters = _match_records(records, validated)
    for group in groups.values():
        group["pairs"] = [(o["correct"], t["correct"]) for o, t, _ in group["pairs"]]
    return groups, counters


def paired_records(records: list[dict], validated: list[dict]) -> dict[tuple[str, str], list]:
    """The records behind pair_records(): (twist, strength) -> list of
    (original record, twisted record, variant), one per usable pair."""
    groups, _ = _match_records(records, validated)
    return {key: group["pairs"] for key, group in groups.items()}


def wilson(successes: int, n: int) -> tuple[float, float]:
    """Wilson 95% interval for successes / n. n must be positive."""
    low, high = proportion_confint(successes, n, alpha=ALPHA, method="wilson")
    return float(low), float(high)


def _drop_ci(b: int, c: int, n: int) -> tuple[float, float] | None:
    """Paired 95% Wald interval for (b - c) / n, or None when b + c == 0.

    Without flips the formula gives zero width, which would wrongly suggest
    that the drop is known exactly.
    """
    if b + c == 0:
        return None
    drop = (b - c) / n
    # max() guards against a tiny negative from floating-point rounding.
    se = sqrt(max(0.0, b + c - (b - c) ** 2 / n)) / n
    return drop - Z_95 * se, drop + Z_95 * se


def _mcnemar_p(b: int, c: int) -> float:
    if b + c == 0:
        return 1.0
    # McNemar uses only the two flip counts, so the diagonal can be zero.
    return float(mcnemar([[0, b], [c, 0]], exact=True).pvalue)


def compute_group_stats(group: dict) -> dict:
    """Statistics for one group from pair_records().

    Accuracies, intervals and the drop are fractions (0 to 1) over the paired
    items only, and None when there are no pairs. drop_ci is also None when no
    answer flipped (no_flips is then True). p_holm is None here because
    it depends on the other groups; analyze() fills it in.

    If several twisted runs exist, pairs from different runs share items, so
    the pooled McNemar p-value is slightly optimistic; the report must say this.
    """
    pairs = group["pairs"]
    n = len(pairs)
    right_right = pairs.count((True, True))
    right_wrong = pairs.count((True, False))
    wrong_right = pairs.count((False, True))
    wrong_wrong = pairs.count((False, False))
    original_right = right_right + right_wrong
    twisted_right = right_right + wrong_right

    return {
        "twist": group["twist"],
        "strength": group["strength"],
        "family": group["family"],
        "category": group["category"],
        "control": group["control"],
        "control_flag_from_generator": group["control_flag_from_generator"],
        "n_pairs": n,
        "n_excluded_null": group["n_excluded_null"],
        "n_unmatched": group["n_unmatched"],
        "n_skipped_not_passed": group["n_skipped_not_passed"],
        "right_right": right_right,
        "right_wrong": right_wrong,
        "wrong_right": wrong_right,
        "wrong_wrong": wrong_wrong,
        "acc_original": original_right / n if n else None,
        "acc_twisted": twisted_right / n if n else None,
        "ci_original": wilson(original_right, n) if n else None,
        "ci_twisted": wilson(twisted_right, n) if n else None,
        # Equals acc_original - acc_twisted, without the rounding error.
        "drop": (right_wrong - wrong_right) / n if n else None,
        "drop_ci": _drop_ci(right_wrong, wrong_right, n),
        "no_flips": right_wrong + wrong_right == 0,
        "p_mcnemar": _mcnemar_p(right_wrong, wrong_right),
        "p_holm": None,
    }


def analyze(records: list[dict], validated: list[dict]) -> list[dict]:
    """Per-group statistics, sorted by control, twist and strength_sort_key().

    p_holm is Holm-adjusted across the non-control groups only, which include
    stress tests (see is_control()); controls keep
    their raw p_mcnemar and have p_holm None. Run counts and overall totals
    are in the counters returned by pair_records() (see also run_info()).

    If several twisted runs exist, pairs from different runs share items, so
    the pooled McNemar p-value is slightly optimistic; the report must say this.
    """
    groups, _ = pair_records(records, validated)
    results = [compute_group_stats(group) for group in groups.values()]
    results.sort(key=lambda r: (r["control"], r["twist"], strength_sort_key(r["strength"])))

    tested = [r for r in results if not r["control"]]
    if tested:
        adjusted = multipletests([r["p_mcnemar"] for r in tested], alpha=ALPHA, method="holm")[1]
        for result, p_holm in zip(tested, adjusted):
            result["p_holm"] = float(p_holm)
    return results

"""Noise floor: how much accuracy moves between runs when nothing is twisted."""

from __future__ import annotations

from twisttest.analysis.stats import index_originals


def noise_floor(records: list[dict]) -> dict:
    """Spread of original accuracy across runs, over the same items in each run.

    Only original records are used, and only items with a readable answer
    (correct is not None) in every run. floor is the highest minus the lowest
    run accuracy, as a fraction. It is None, and available is False, with fewer
    than two runs or no usable item.
    """
    originals = index_originals(records)
    runs = sorted({run for _, run in originals})
    readable = {key for key, record in originals.items() if record["correct"] is not None}
    items = {
        item_id
        for item_id in {item_id for item_id, _ in originals}
        if all((item_id, run) in readable for run in runs)
    }
    n = len(items)
    n_right = {run: sum(originals[item_id, run]["correct"] for item_id in items) for run in runs}
    available = len(runs) >= 2 and n > 0
    return {
        "n_runs": len(runs),
        "items_used": n,
        "accuracy_by_run": {run: n_right[run] / n for run in runs} if n else {},
        # Subtracting counts avoids the rounding error of subtracting
        # accuracies, so a drop exactly equal to the floor compares as equal.
        "floor": (max(n_right.values()) - min(n_right.values())) / n if available else None,
        "available": available,
    }

"""Plain-English verdicts for the rows returned by stats.analyze()."""

from __future__ import annotations

from twisttest.analysis.stats import ALPHA

INSIDE_NOISE = "inside the noise"
REAL_DROP = "real drop"
REAL_GAIN = "real gain"
NOT_CLEAR = "not clearly real"
CONTROL_OK = "control ok"
CONTROL_WARNING = "control warning"


def label_row(row: dict, noise: dict) -> str:
    """Verdict for one row, given the noise_floor() dict.

    Controls are judged on the raw p_mcnemar, other twists on p_holm. A row
    without pairs has no drop and no interval, so it gets the fallback label.
    """
    control = row["control"]
    if noise["available"] and row["drop"] is not None and abs(row["drop"]) <= noise["floor"]:
        return CONTROL_OK if control else INSIDE_NOISE

    p = row["p_mcnemar"] if control else row["p_holm"]
    if p is not None and p < ALPHA and row["drop_ci"] is not None:
        low, high = row["drop_ci"]
        if low > 0:
            return CONTROL_WARNING if control else REAL_DROP
        if high < 0 and not control:
            return REAL_GAIN
    return CONTROL_OK if control else NOT_CLEAR


def explain_label(row: dict, noise: dict) -> str:
    """The numbers behind label_row(), as one short sentence."""
    if row["drop"] is None:
        parts = ["no usable pairs, so nothing was measured"]
    else:
        change = "gain" if row["drop"] < 0 else "drop"
        parts = [f"{change} {abs(row['drop']) * 100:.1f} points"]
        p, kind = (
            (row["p_mcnemar"], "before any adjustment")
            if row["control"]
            else (row["p_holm"], "after Holm")
        )
        if p is not None:
            parts.append(f"{'p<0.001' if p < 0.001 else f'p={p:.3f}'} {kind}")
    if noise["available"]:
        parts.append(f"noise floor {noise['floor'] * 100:.1f} points")
    else:
        parts.append("noise floor unavailable (needs 2+ runs)")
    return ", ".join(parts)

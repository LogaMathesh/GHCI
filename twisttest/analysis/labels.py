"""Plain-English verdicts for the rows returned by stats.analyze()."""

from __future__ import annotations

from twisttest.analysis.stats import ALPHA

INSIDE_NOISE = "inside the noise"
REAL_DROP = "real drop"
REAL_GAIN = "real gain"
NOT_CLEAR = "not clearly real"
CONTROL_OK = "control ok"
CONTROL_WARNING = "control warning"

# A smaller drop on a control is ignored, however significant: with enough
# questions even a trivial difference gets a small p-value.
CONTROL_MIN_DROP = 0.02


def _significant_drop(row: dict) -> bool:
    """Controls are judged on the raw p_mcnemar, other twists on p_holm."""
    p = row["p_mcnemar"] if row["control"] else row["p_holm"]
    return p is not None and p < ALPHA and row["drop_ci"] is not None and row["drop_ci"][0] > 0


def label_row(row: dict, noise: dict) -> str:
    """Verdict for one row, given the noise_floor() dict.

    A control also needs a drop of at least CONTROL_MIN_DROP to raise a
    warning. A row without pairs has no drop and no interval, so it gets the
    fallback label.
    """
    inside_noise = (
        noise["available"] and row["drop"] is not None and abs(row["drop"]) <= noise["floor"]
    )
    if row["control"]:
        warn = _significant_drop(row) and row["drop"] >= CONTROL_MIN_DROP and not inside_noise
        return CONTROL_WARNING if warn else CONTROL_OK
    if inside_noise:
        return INSIDE_NOISE
    if _significant_drop(row):
        return REAL_DROP
    if row["p_holm"] is not None and row["p_holm"] < ALPHA and row["drop_ci"] is not None:
        if row["drop_ci"][1] < 0:
            return REAL_GAIN
    return NOT_CLEAR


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
    if row["control"] and _significant_drop(row) and row["drop"] < CONTROL_MIN_DROP:
        parts.append(
            f"significant but ignored because it is smaller than {CONTROL_MIN_DROP * 100:g} points"
        )
    return ", ".join(parts)

import pytest

from twisttest.analysis.labels import explain_label, label_row
from twisttest.analysis.noise import noise_floor

NOISE = {"n_runs": 3, "items_used": 50, "accuracy_by_run": {}, "floor": 0.02, "available": True}
NO_NOISE = {**NOISE, "n_runs": 1, "floor": None, "available": False}


def originals(*n_right, n=50):
    """n items per run, the first n_right of them correct."""
    return [
        {"item_id": f"i{i}", "variant_id": None, "kind": "original", "model": "m", "run": run,
         "correct": i < right}
        for run, right in enumerate(n_right, start=1) for i in range(n)
    ]


def row(drop, p, ci, control=False):
    return {"control": control, "drop": drop, "drop_ci": ci,
            "p_mcnemar": p, "p_holm": None if control else p}


def test_floor_is_the_spread_across_runs():
    noise = noise_floor(originals(30, 32, 31))
    assert noise["accuracy_by_run"] == pytest.approx({1: 0.60, 2: 0.64, 3: 0.62})
    assert noise["floor"] == pytest.approx(0.04)
    assert noise["available"] is True
    assert (noise["n_runs"], noise["items_used"]) == (3, 50)


def test_one_run_has_no_floor():
    noise = noise_floor(originals(30))
    assert noise["available"] is False and noise["floor"] is None
    assert noise["accuracy_by_run"] == {1: 0.6}


def test_item_unreadable_or_missing_in_one_run_is_excluded():
    records = originals(30, 32)
    records[0]["correct"] = None  # item i0, run 1
    del records[-1]  # item i49, run 2
    noise = noise_floor(records)
    assert noise["items_used"] == 48
    assert noise["accuracy_by_run"] == pytest.approx({1: 29 / 48, 2: 31 / 48})


def test_no_shared_item_has_no_floor():
    records = originals(1, 1, n=1)
    records[0]["correct"] = None
    noise = noise_floor(records)
    assert (noise["n_runs"], noise["items_used"]) == (2, 0)
    assert noise["available"] is False and noise["floor"] is None
    assert noise_floor([])["available"] is False


def test_twisted_records_are_ignored():
    records = originals(30, 32)
    twisted = {**records[0], "kind": "twisted", "variant_id": "v", "run": 9, "correct": False}
    assert noise_floor(records + [twisted]) == noise_floor(records)


@pytest.mark.parametrize("noise, result, expected", [
    (NOISE, row(0.01, 0.001, (0.005, 0.015)), "inside the noise"),
    (NOISE, row(0.02, 0.001, (0.01, 0.03)), "inside the noise"),  # exactly the floor
    (NOISE, row(-0.01, 0.001, (-0.015, -0.005)), "inside the noise"),
    (NOISE, row(0.12, 0.001, (0.08, 0.16)), "real drop"),
    (NO_NOISE, row(0.12, 0.001, (0.08, 0.16)), "real drop"),
    (NOISE, row(0.12, 0.5, (0.08, 0.16)), "not clearly real"),
    (NOISE, row(0.12, 0.04, (-0.01, 0.25)), "not clearly real"),
    (NOISE, row(-0.12, 0.001, (-0.16, -0.08)), "real gain"),
    (NO_NOISE, row(0.0, 1.0, None), "not clearly real"),
    (NOISE, row(None, 1.0, None), "not clearly real"),
    (NOISE, row(0.12, 0.001, (0.08, 0.16), control=True), "control warning"),
    (NOISE, row(0.12, 0.5, (0.08, 0.16), control=True), "control ok"),
    (NOISE, row(0.01, 0.001, (0.005, 0.015), control=True), "control ok"),
    (NO_NOISE, row(0.01, 0.001, (0.005, 0.015), control=True), "control ok"),
    (NO_NOISE, row(0.02, 0.001, (0.01, 0.03), control=True), "control warning"),  # exactly 2 points
    ({**NOISE, "floor": 0.013}, row(0.03, 0.001, (0.02, 0.04), control=True), "control warning"),
    ({**NOISE, "floor": 0.04}, row(0.03, 0.001, (0.02, 0.04), control=True), "control ok"),
    (NO_NOISE, row(0.03, 0.04, (-0.01, 0.07), control=True), "control ok"),
    (NOISE, row(None, 1.0, None, control=True), "control ok"),
    (NOISE, row(-0.12, 0.001, (-0.16, -0.08), control=True), "control ok"),
])
def test_labels(noise, result, expected):
    assert label_row(result, noise) == expected


def test_reasons():
    big = row(0.121, 0.004, (0.08, 0.16))
    assert explain_label(big, NOISE) == "drop 12.1 points, p=0.004 after Holm, noise floor 2.0 points"
    assert "noise floor unavailable (needs 2+ runs)" in explain_label(big, NO_NOISE)
    assert explain_label(row(-0.03, 0.0001, (-0.04, -0.02)), NOISE).startswith(
        "gain 3.0 points, p<0.001 after Holm")
    assert "Holm" not in explain_label(row(0.1, 0.2, (0, 0.2), control=True), NOISE)
    assert "no usable pairs" in explain_label(row(None, 1.0, None), NOISE)


def test_reason_says_when_a_small_control_drop_is_ignored():
    text = "significant but ignored because it is smaller than 2 points"
    small = row(0.015, 0.001, (0.01, 0.02), control=True)
    assert text in explain_label(small, NO_NOISE)
    for other in (row(0.015, 0.5, (-0.01, 0.04), control=True),  # not significant
                  row(0.03, 0.001, (0.02, 0.04), control=True),  # large enough
                  row(0.015, 0.001, (0.01, 0.02))):  # not a control
        assert "ignored" not in explain_label(other, NO_NOISE)

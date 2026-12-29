import pytest
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

from twisttest.analysis.io import read_jsonl
from twisttest.analysis.stats import analyze, pair_records


def original(item, correct, run=1):
    return {"item_id": item, "variant_id": None, "kind": "original", "model": "m",
            "run": run, "correct": correct}


def twisted(item, correct, run=1, twist="typos", strength="0.10"):
    return {"item_id": item, "variant_id": f"{item}__{twist}__{strength}__42", "kind": "twisted",
            "model": "m", "run": run, "correct": correct}


def variant(item, twist="typos", strength="0.10", control=False, status="passed"):
    return {"variant_id": f"{item}__{twist}__{strength}__42", "item_id": item, "twist": twist,
            "strength": strength, "control": control, "validator_status": status}


def make_group(rr=0, rw=0, wr=0, ww=0, twist="typos", strength="0.10", control=False):
    """Records and variants giving exactly these flip counts, on items unique to the group."""
    outcomes = ([(True, True)] * rr + [(True, False)] * rw
                + [(False, True)] * wr + [(False, False)] * ww)
    records, validated = [], []
    for i, (before, after) in enumerate(outcomes):
        item = f"{twist}-{strength}-{i}"
        records += [original(item, before), twisted(item, after, twist=twist, strength=strength)]
        validated.append(variant(item, twist, strength, control))
    return records, validated


def test_known_counts():
    [result] = analyze(*make_group(rr=4, rw=3, wr=1, ww=2))
    assert (result["right_right"], result["right_wrong"]) == (4, 3)
    assert (result["wrong_right"], result["wrong_wrong"]) == (1, 2)
    assert result["n_pairs"] == 10
    assert result["acc_original"] == pytest.approx(0.7)
    assert result["acc_twisted"] == pytest.approx(0.5)
    assert result["drop"] == pytest.approx(0.2)
    # By hand: se = sqrt(4 - 2^2/10) / 10 = sqrt(3.6) / 10
    margin = 1.96 * 3.6**0.5 / 10
    assert result["drop_ci"] == pytest.approx((0.2 - margin, 0.2 + margin))


def test_wilson_interval_matches_formula():
    [result] = analyze(*make_group(rr=4, rw=3, wr=1, ww=2))
    z, n = 1.959964, 10
    for p, interval in ((0.7, result["ci_original"]), (0.5, result["ci_twisted"])):
        centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
        half = z * (p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5 / (1 + z**2 / n)
        assert interval == pytest.approx((centre - half, centre + half), abs=1e-6)


def test_mcnemar_exact_matches_binomial_test():
    [result] = analyze(*make_group(rr=20, rw=10, wr=2, ww=5))
    assert result["p_mcnemar"] == pytest.approx(binomtest(2, 12, 0.5).pvalue)


def test_no_flips_gives_p_one():
    [result] = analyze(*make_group(rr=5, ww=5))
    assert result["p_mcnemar"] == 1.0
    assert result["drop"] == 0


def test_no_flips_gives_no_drop_interval():
    [still] = analyze(*make_group(rr=5, ww=5))
    assert still["drop_ci"] is None and still["no_flips"] is True
    # Equal flips both ways also give a zero drop, but with a real interval.
    [balanced] = analyze(*make_group(rr=5, rw=2, wr=2))
    assert balanced["drop"] == 0 and balanced["no_flips"] is False
    low, high = balanced["drop_ci"]
    assert low < 0 < high


def test_nulls_are_excluded_and_counted():
    records = [original("a", True), twisted("a", None),
               original("b", None), twisted("b", True),
               original("c", None), twisted("c", None),
               original("d", True), twisted("d", True)]
    [result] = analyze(records, [variant(item) for item in "abcd"])
    assert result["n_excluded_null"] == 3
    assert result["n_pairs"] == result["right_right"] == 1
    assert result["acc_original"] == result["acc_twisted"] == 1.0


def test_missing_original_is_unmatched():
    records = [original("a", True), twisted("a", True), twisted("b", False)]
    [result] = analyze(records, [variant("a"), variant("b")])
    assert result["n_unmatched"] == 1
    assert result["n_pairs"] == 1
    assert result["right_wrong"] == result["wrong_wrong"] == 0


@pytest.mark.parametrize("status", ["flagged", "rejected", "unverified"])
def test_only_passed_variants_are_used(status):
    records = [original("a", True), twisted("a", True), original("b", True), twisted("b", False)]
    [result] = analyze(records, [variant("a"), variant("b", status=status)])
    assert result["n_skipped_not_passed"] == 1
    assert result["n_pairs"] == result["right_right"] == 1
    assert result["n_excluded_null"] == result["n_unmatched"] == 0


def test_pairing_uses_the_same_run():
    records = [original("a", True, run=1), twisted("a", False, run=2)]
    [result] = analyze(records, [variant("a")])
    assert result["n_pairs"] == 0
    assert result["n_unmatched"] == 1

    records.append(original("a", False, run=2))
    [result] = analyze(records, [variant("a")])
    assert result["wrong_wrong"] == result["n_pairs"] == 1


def test_holm_covers_only_non_controls():
    records, validated = [], []
    for group in (make_group(rr=20, rw=10, wr=2, strength="0.10"),
                  make_group(rr=20, rw=8, wr=1, strength="0.20"),
                  make_group(rr=20, rw=9, twist="spacing", strength="1.0", control=True)):
        records += group[0]
        validated += group[1]
    first, second, control = analyze(records, validated)

    assert control["control"] and control["p_holm"] is None
    assert control["p_mcnemar"] == pytest.approx(binomtest(0, 9, 0.5).pvalue)
    raw = [binomtest(2, 12, 0.5).pvalue, binomtest(1, 9, 0.5).pvalue]
    expected = multipletests(raw, method="holm")[1]
    assert [first["p_holm"], second["p_holm"]] == pytest.approx(list(expected))
    # Holm over two tests doubles the smallest p; a third test would triple it.
    assert min(first["p_holm"], second["p_holm"]) == pytest.approx(2 * min(raw))


def test_sorted_by_control_twist_and_numeric_strength():
    records, validated = [], []
    for twist, strength, control in (("a_control", "1.0", True), ("typos", "10", False),
                                     ("typos", "9", False), ("digits", "1.0", False)):
        group = make_group(rr=1, twist=twist, strength=strength, control=control)
        records += group[0]
        validated += group[1]
    order = [(r["twist"], r["strength"]) for r in analyze(records, validated)]
    assert order == [("digits", "1.0"), ("typos", "9"), ("typos", "10"), ("a_control", "1.0")]


def test_empty_input():
    assert analyze([], []) == []
    groups, counters = pair_records([], [])
    assert groups == {}
    assert set(counters.values()) == {0}


def test_group_without_pairs_has_no_estimates():
    [result] = analyze([], [variant("a")])
    assert result["n_pairs"] == 0
    for name in ("acc_original", "acc_twisted", "ci_original", "ci_twisted", "drop", "drop_ci"):
        assert result[name] is None


def test_counters_report_runs_and_unknown_variants():
    records = [original("a", True, run=run) for run in (1, 2, 3)]
    records += [twisted("a", True), twisted("unknown", True)]
    _, counters = pair_records(records, [variant("a")])
    assert counters["n_original_runs"] == 3
    assert counters["n_twisted_runs"] == 1
    assert counters["n_unknown_variant"] == 1


def test_ambiguous_input_is_refused():
    with pytest.raises(ValueError, match="duplicate original"):
        analyze([original("a", True), original("a", False)], [])
    with pytest.raises(ValueError, match="duplicate twisted"):
        analyze([twisted("a", True), twisted("a", False)], [variant("a")])
    with pytest.raises(ValueError, match="duplicate variant"):
        analyze([], [variant("a"), variant("a")])
    with pytest.raises(ValueError, match="several models"):
        analyze([original("a", True), {**original("b", True), "model": "other"}], [])


def test_read_jsonl(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"q": "٣"}\n\n{"q": null}\n', encoding="utf-8")
    assert read_jsonl(path) == [{"q": "٣"}, {"q": None}]


@pytest.mark.parametrize("bad", [b"{oops", b"[1, 2]", b'{"q": "\xff"}'])
def test_read_jsonl_names_file_and_line(tmp_path, bad):
    path = tmp_path / "bad.jsonl"
    path.write_bytes(b'{"ok": 1}\n' + bad + b"\n")
    with pytest.raises(ValueError, match=r"bad\.jsonl, line 2"):
        read_jsonl(path)

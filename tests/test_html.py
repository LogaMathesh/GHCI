import copy
import json
import re
from html import escape
from html.parser import HTMLParser

import pytest

from tools.make_sample_records import main as make_sample
from twisttest.report.build import build_report, main
from twisttest.report.html import SECTIONS, banners, diff_words, format_chance, headline, render_html

ATTACK = "<script>alert(1)</script>"


def row(twist="typos", strength="0.20", drop=0.121, label="real drop", **changes):
    return {
        "twist": twist, "strength": strength, "family": "safe", "category": None, "control": False,
        "control_flag_from_generator": False, "n_pairs": 100, "n_excluded_null": 0, "n_unmatched": 0,
        "n_skipped_not_passed": 0, "right_right": 50, "right_wrong": 14, "wrong_right": 2,
        "wrong_wrong": 34, "acc_original": 0.64, "acc_twisted": 0.64 - drop,
        "ci_original": [0.5, 0.7], "ci_twisted": [0.4, 0.6], "drop": drop,
        "drop_ci": [drop - 0.03, drop + 0.03], "no_flips": False, "p_mcnemar": 0.0002,
        "p_holm": 0.0004, "label": label, "reason": f"reason for {twist}", **changes,
    }


def control(label="control ok", **changes):
    return row("spacing", "1.0", 0.001, label, control=True, p_holm=None, p_mcnemar=0.5, **changes)


@pytest.fixture
def report():
    """A complete report that raises no banner."""
    return {
        "claim": {"claimed_accuracy": 0.7, "source": "run_manifest.json",
                  "difference_vs_reproduced": -0.048},
        "reproduced": {"accuracy": 0.652, "ci": [0.64, 0.664], "n": 5872,
                       "per_run": {"1": 0.65, "2": 0.654}, "note": "a note"},
        "twists": [row(strength="0.05", drop=0.004, label="inside the noise"), row()],
        "controls": [control()],
        "noise": {"n_runs": 2, "items_used": 90, "accuracy_by_run": {"1": 0.65, "2": 0.663},
                  "floor": 0.013, "available": True},
        "examples": {
            "group": {"twist": "typos", "strength": "0.20"}, "chosen_because": "largest real drop",
            "examples": [{
                "item_id": "i1", "variant_id": "v1", "twist": "typos", "strength": "0.20", "run": 1,
                "original_question": "How many are left?", "twisted_question": "How many are lfet?",
                "expected_answer": "11", "original_output": "Answer: 11", "original_extracted": "11",
                "twisted_output": "Answer: 13", "twisted_extracted": "13"}]},
        "validator": {"status_counts": {"passed": 90, "flagged": 5, "rejected": 5, "unverified": 0},
                      "summary": {"agreement": 0.9, "notes": {"reviewer": "fine"}},
                      "handcheck_rows": 20},
        "run_info": {
            "run_id": "demo", "models": ["m"], "n_items": 100, "n_original_runs": 2,
            "n_twisted_runs": 1,
            "dropped": {"excluded_null": 3, "unmatched": 0, "not_passed": 10, "unknown_variant": 0},
            "is_sample": False,
            "manifest_check": {"checked": ["records.jsonl"], "mismatched": [], "unverified": [],
                               "manifest_found": True},
            "limitations": ["A limitation."]},
    }


def section(page, name):
    return page.split(f'<section id="{name}"')[1].split("</section>")[0]


# --- headline ---------------------------------------------------------------


def test_headline_with_claim(report):
    text = ("Claimed 70.0%. We measured 65.2%. Of 2 twists tested, 1 showed a real drop; "
            "the biggest was typos 0.20 (-12.1 points).")
    assert headline(report) == text
    assert text in section(render_html(report), "headline")


def test_headline_without_claim(report):
    report["claim"]["claimed_accuracy"] = None
    assert headline(report) == (
        "No claimed accuracy was provided. We measured 65.2%. Of 2 twists tested, 1 showed a real "
        "drop; the biggest was typos 0.20 (-12.1 points).")


def test_headline_names_the_biggest_real_drop(report):
    report["twists"] += [row("rare", "1.0", 0.4, "not clearly real"), row("digits", "1.0", 0.2)]
    assert headline(report).endswith(
        "Of 4 twists tested, 2 showed a real drop; the biggest was digits 1.0 (-20.0 points).")


def test_headline_when_no_drop_is_real(report):
    report["twists"][1]["label"] = "not clearly real"
    assert headline(report) == ("Claimed 70.0%. We measured 65.2%. "
                                "None of the 2 twists showed a clear drop under our tests.")


def test_headline_without_twisted_results(report):
    text = "No twisted results yet. We measured 65.2% on the original questions."
    untested = row(n_pairs=0, drop=0.0, label="not clearly real")
    untested["drop"] = None
    report["twists"].append(untested)
    assert "Of 2 twists tested" in headline(report)  # a twist without pairs was not tested
    report["twists"] = [untested]
    assert headline(report) == text
    report["twists"] = []
    assert headline(report) == text


def test_headline_without_originals(report):
    report["reproduced"]["accuracy"] = None
    assert headline(report) == "No original results to report."


# --- safety -----------------------------------------------------------------


def test_data_is_escaped(report):
    def poison(value):
        """Put the attack into every text of the report, keys included."""
        if isinstance(value, dict):
            return {key: poison(item) for key, item in value.items()}
        if isinstance(value, list):
            return [poison(item) for item in value]
        return value + ATTACK if isinstance(value, str) else value

    clean_scripts = render_html(report).count("<script")
    report = poison(report)
    report["validator"]["summary"][ATTACK] = ATTACK
    report["validator"]["status_counts"][ATTACK] = 1
    page = render_html(report)
    assert ATTACK not in page
    assert page.count("<script") == clean_scripts == 1
    example = section(page, "examples")
    # The word diff splits on whitespace, so the last word of each question carries the attack.
    assert f"left?{escape(ATTACK)}" in example and f"lfet?{escape(ATTACK)}" in example
    assert f"Answer: 13{escape(ATTACK)}" in example
    assert f"fine{escape(ATTACK)}" in section(page, "validator")


def test_attribute_text_cannot_break_out(report):
    report["twists"][0]["reason"] = '" onmouseover="alert(1)'
    assert '" onmouseover="' not in render_html(report)


def test_no_external_resources(report):
    page = render_html(report)
    for text in ("<link", 'src="http', 'href="http', "url(", "@import", "<img", "<iframe", "fetch("):
        assert text not in page
    assert "http" not in page.replace('xmlns="http://www.w3.org/2000/svg"', "")
    assert "<script src" not in page


def test_wording(report):
    page = render_html(report).lower()
    assert "robustness gap under our tests" in page
    for word in ("false claim", "lied", "fake"):
        assert not re.search(rf"\b{word}\b", page)


# --- banners ----------------------------------------------------------------

BANNERS = {
    "SAMPLE DATA, NOT A REAL RESULT.":
        ("red", lambda r: r["run_info"].update(is_sample=True)),
    "No harmless control twists in this run, so the pipeline sanity check is missing.":
        ("amber", lambda r: r.update(controls=[])),
    "A harmless control shows a drop, so these results may be unreliable.":
        ("red", lambda r: r.update(controls=[control(), control("control warning")])),
    "Noise floor unavailable: needs 2 or more original runs.":
        ("amber", lambda r: r["noise"].update(available=False, floor=None)),
    "No run manifest found: files were not verified as one run.":
        ("amber", lambda r: r["run_info"]["manifest_check"].update(manifest_found=False)),
    "Hash mismatch for records.jsonl, items.jsonl: these files may come from different runs.":
        ("red", lambda r: r["run_info"]["manifest_check"].update(
            mismatched=["records.jsonl", "items.jsonl"])),
}


def test_no_banner_without_a_reason(report):
    assert banners(report) == []
    assert 'class="banner' not in render_html(report)


@pytest.mark.parametrize("text", BANNERS)
def test_each_banner_appears_alone(report, text):
    colour, change = BANNERS[text]
    change(report)
    assert banners(report) == [(colour, text)]
    page = render_html(report)
    assert page.count('class="banner') == 1
    assert page.index(f'class="banner {colour}"') < page.index(text) < page.index("<h1>")


# --- sections ---------------------------------------------------------------


class Structure(HTMLParser):
    """Checks that tags are balanced and collects ids."""

    VOID = {"meta", "br"}

    def __init__(self, page):
        super().__init__()
        self.open, self.ids = [], []
        self.feed(page)
        self.close()
        assert self.open == []

    def handle_starttag(self, tag, attrs):
        self.ids += [value for name, value in attrs if name == "id"]
        if tag not in self.VOID:
            self.open.append(tag)

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        assert self.open.pop() == tag


def test_all_sections_present(report):
    ids = Structure(render_html(report)).ids
    assert len(SECTIONS) == 10 and set(SECTIONS) <= set(ids)
    assert len(ids) == len(set(ids))


def test_null_sections_show_dashes(report):
    report["claim"] = {"claimed_accuracy": None, "source": None, "difference_vs_reproduced": None}
    report["validator"].update(summary=None, handcheck_rows=None)
    report["run_info"]["run_id"] = None
    report["examples"]["examples"][0]["original_question"] = None
    page = render_html(report)
    assert set(SECTIONS) <= set(Structure(page).ids)
    assert "<strong>—</strong>" in section(page, "claim")
    assert "Measured minus claimed" not in page
    assert "Validator summary: —" in page and "Rows checked by hand: —" in page
    assert "<dt>Run id</dt><dd>—</dd>" in page
    assert "question text not available (no items file)" in page
    assert "<title>Twist Test report: m</title>" in page


def test_empty_reports_render(report, tmp_path):
    for name in ("records.jsonl", "validated.jsonl"):
        (tmp_path / name).touch()
    for empty in (build_report(run_dir=tmp_path), {}, dict.fromkeys(report)):
        page = render_html(empty)
        assert set(SECTIONS) <= set(Structure(page).ids)
        assert "No original results to report." in page
        assert "No control twists in this run." in page
        assert "No right-to-wrong examples." in page
        assert "<title>Twist Test report: run</title>" in page
        assert "None" not in page and "<svg" not in page


def test_table_content(report):
    untested = row("untested", "low", n_pairs=0, no_flips=True, drop_ci=None, p_mcnemar=1.0, p_holm=1.0)
    untested["drop"] = None
    report["twists"] += [
        row("stable", "1.0", 0.0, "inside the noise", no_flips=True, drop_ci=None, family="other"),
        {**untested, "family": "other"}]
    table = section(render_html(report), "twists")
    assert re.findall(r"Family: (\w+)", table) == ["safe", "other"]
    lines = {re.search(r'scope="row"[^>]*>(\w+)', line)[1]: line
             for line in re.findall(r"<tr data-verdict.*?</tr>", table)}
    assert "12.1<small>9.1 to 15.1</small>" in lines["typos"]
    assert "14 / 2" in lines["typos"]
    assert 'title="reason for typos"' in lines["typos"]
    assert "<small>reason for typos</small>" in lines["typos"]
    assert "<small>no flips</small>" in lines["stable"]
    # Without pairs nothing was measured, so neither "no flips" nor a 100% chance is claimed.
    assert "no flips" not in lines["untested"] and "%" not in lines["untested"].split("verdict")[-1]
    assert "100.0%" not in lines["untested"]


def test_sort_positions_follow_the_numbers(report):
    report["twists"] = [row(strength=s, drop=d) for s, d in
                        (("high", 0.1), ("0.5", -0.02), ("low", 0.1), ("10", 0.3))]
    table = section(render_html(report), "twists")
    ranks = [re.findall(r'data-rank="(\d*)"', line)
             for line in re.findall(r"<tr data-verdict.*?</tr>", table)]
    assert [r[1] for r in ranks] == ["3", "0", "2", "1"]  # strength
    assert [r[5] for r in ranks] == ["1", "0", "1", "2"]  # drop


@pytest.mark.parametrize("p_holm, p_mcnemar, expected", [
    (0.0004, 0.0001, "under 0.1%"),
    (0.0234, 0.01, "2.3%"),
    (0.001, 0.001, "0.1%"),
    (1.0, 0.4, "100.0%"),
    (None, 0.0234, "2.3% (not adjusted)"),
    (None, 0.0004, "under 0.1% (not adjusted)"),
])
def test_chance_format(report, p_holm, p_mcnemar, expected):
    changed = row(p_holm=p_holm, p_mcnemar=p_mcnemar)
    assert format_chance(changed) == expected
    report["twists"] = [changed]
    assert f">{expected}<small>raw p = " in section(render_html(report), "twists")


# --- chart ------------------------------------------------------------------


def test_chart_has_one_title_per_measured_twist(report):
    untested = row("untested", n_pairs=0)
    untested["drop"] = None
    report["twists"].append(untested)
    chart = section(render_html(report), "chart")
    assert re.findall("<title>(.*?)</title>", chart) == [
        "typos 0.05: drop 0.4 points, 95% range -2.6 to 3.4, 100 pairs, inside the noise",
        "typos 0.20: drop 12.1 points, 95% range 9.1 to 15.1, 100 pairs, real drop"]
    assert 'role="img"' in chart and "aria-label" in chart


def test_chart_whiskers_need_an_interval(report):
    assert section(render_html(report), "chart").count('class="whisker"') == 2
    report["twists"][0]["drop_ci"] = None
    assert section(render_html(report), "chart").count('class="whisker"') == 1


def test_chart_noise_band(report):
    assert 'class="noise-band"' in render_html(report)
    report["noise"].update(available=False, floor=None)
    assert 'class="noise-band"' not in render_html(report)


def test_chart_draws_negative_drops_left_of_zero(report):
    report["twists"] = [row(drop=-0.08, label="real gain"), row(drop=0.08)]
    chart = section(render_html(report), "chart")
    zero = float(re.search(r'class="zero" x1="([\d.]+)"', chart)[1])
    bars = re.findall(r'class="bar clear" d="M([\d.]+) \d+H([\d.]+)', chart)
    assert [float(start) for start, _ in bars] == [zero, zero]
    assert float(bars[0][1]) < zero < float(bars[1][1])


@pytest.mark.parametrize("drop", [0.0, 0.00001, 1.0, -1.0])
def test_chart_handles_extreme_scales(report, drop):
    report["noise"].update(available=False, floor=None)
    report["twists"] = [row(drop=drop, drop_ci=None)]
    chart = section(render_html(report), "chart")
    assert 2 <= chart.count('class="grid"') <= 11
    assert "nan" not in chart and "inf" not in chart


# --- diff -------------------------------------------------------------------


def test_diff_marks_only_changed_words():
    assert diff_words("How many pencils are left?", "How many pnecils are lfet?") == (
        "How many <mark>pencils</mark> are <mark>left?</mark>",
        "How many <mark>pnecils</mark> are <mark>lfet?</mark>")


def test_diff_of_added_words_marks_one_side():
    assert diff_words("a b", "a new b") == ("a b", "a <mark>new</mark> b")


def test_diff_of_identical_text_marks_nothing():
    assert diff_words("same  words\nhere", "same  words\nhere") == ("same  words\nhere",) * 2
    assert diff_words("", "") == ("", "")


def test_diff_escapes_before_marking():
    assert diff_words("x <b> & y", "x <i> & y") == (
        "x <mark>&lt;b&gt;</mark> &amp; y", "x <mark>&lt;i&gt;</mark> &amp; y")


# --- determinism and the command line ---------------------------------------


def test_rendering_is_deterministic_and_leaves_the_report_alone(report):
    before = copy.deepcopy(report)
    assert render_html(report) == render_html(report)
    assert report == before


def test_cli_writes_both_files(tmp_path, capsys):
    make_sample(["--items", "100", "--out-dir", str(tmp_path)])
    capsys.readouterr()
    main(["--run-dir", str(tmp_path), "--out", str(tmp_path / "a")])
    assert capsys.readouterr().out.splitlines() == [
        f"wrote {tmp_path / 'a' / 'report.json'}", f"wrote {tmp_path / 'a' / 'report.html'}"]
    main(["--run-dir", str(tmp_path), "--out", str(tmp_path / "b")])
    page = (tmp_path / "a" / "report.html").read_bytes()
    assert page == (tmp_path / "b" / "report.html").read_bytes()
    # The page depends on report.json alone.
    saved = json.loads((tmp_path / "a" / "report.json").read_text(encoding="utf-8"))
    assert page == render_html(saved).encode("utf-8")
    Structure(page.decode("utf-8"))


def test_cli_no_html(tmp_path, capsys):
    make_sample(["--items", "20", "--out-dir", str(tmp_path)])
    main(["--run-dir", str(tmp_path), "--no-html"])
    assert (tmp_path / "report.json").exists() and not (tmp_path / "report.html").exists()
    assert capsys.readouterr().err == ""
    main(["--run-dir", str(tmp_path)])
    main(["--run-dir", str(tmp_path), "--no-html"])
    assert "from an earlier build" in capsys.readouterr().err

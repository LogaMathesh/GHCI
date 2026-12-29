from twisttest import preview


def record(item, kind, correct, twist=None, run=1):
    return {"id": f"{item}__{twist}__1.0__42" if twist else item, "item_id": item, "kind": kind,
            "run": run, "correct": correct, "answer": "5", "extracted": "4"}


def test_pairs_flips_and_exclusions():
    records = [
        record("a", "original", True), record("b", "original", False),
        record("c", "original", None),
        record("a", "twisted", False, "casing"),  # right to wrong
        record("b", "twisted", True, "casing"),   # wrong to right
        record("c", "twisted", False, "casing"),  # original unreadable
        record("a", "twisted", None, "spacing"),  # twisted unreadable
        record("d", "twisted", True, "spacing"),  # no original
    ]
    overall, twists, flips = preview.summarize(records)
    assert (overall["right"], overall["wrong"], overall["unreadable"]) == (1, 1, 1)
    casing = twists["casing 1.0"]
    assert (casing["pairs"], casing["original_right"], casing["twisted_right"]) == (2, 1, 1)
    assert (casing["right_to_wrong"], casing["wrong_to_right"], casing["excluded"]) == (1, 1, 1)
    spacing = twists["spacing 1.0"]
    assert (spacing["pairs"], spacing["excluded"], spacing["no_original"]) == (0, 1, 1)
    assert [r["item_id"] for r in flips] == ["a"]

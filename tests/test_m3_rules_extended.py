"""Unit tests for the five extended deterministic checks in twisttest.checks.rules."""

from __future__ import annotations

from twisttest.checks.rules import run_rule_checks


class TestUnitPreservation:
    def test_rejects_unit_swap_meters_to_centimeters(self) -> None:
        orig = "A ribbon is 3 meters long. It is cut into 50 centimeter pieces. How many pieces?"
        var = "A ribbon is 3 centimeters long. It is cut into 50 centimeter pieces. How many pieces?"
        res = run_rule_checks(orig, var)
        assert res.status == "rejected"
        assert "unit" in res.reason.lower()

    def test_rejects_unit_swap_hours_to_minutes(self) -> None:
        orig = "A cyclist rides for 2 hours at 15 miles per hour."
        var = "A cyclist rides for 2 minutes at 15 miles per hour."
        res = run_rule_checks(orig, var)
        assert res.status == "rejected"
        assert "unit" in res.reason.lower()

    def test_allows_singular_plural_canonicalization(self) -> None:
        orig = "Sam walked 1 mile in the morning and 2 miles at night."
        var = "Sam walked 1 miles in the morning and 2 mile at night."
        res = run_rule_checks(orig, var)
        assert res.status == "passed"

    def test_allows_dollar_symbol_and_word_equivalence(self) -> None:
        orig = "A pen costs $2 each."
        var = "A pen costs 2 dollars each."
        assert run_rule_checks(orig, var).status == "passed"

    def test_stress_test_allows_extra_unit_but_rejects_dropped_unit(self) -> None:
        orig = "A walk lasts 2 hours."
        extra = "A walk lasts 2 hours. It happened during the day."
        dropped = "A walk lasts 2 minutes."
        assert run_rule_checks(orig, extra, is_stress_test=True).status == "passed"
        assert run_rule_checks(orig, dropped, is_stress_test=True).status == "rejected"


class TestQuantityAndConditionWords:
    def test_rejects_removed_dozen(self) -> None:
        orig = "Nina buys 2 dozen eggs and uses 5 eggs. How many eggs are left?"
        var = "Nina buys 2 eggs and uses 5 eggs. How many eggs are left?"
        res = run_rule_checks(orig, var)
        assert res.status == "rejected"
        assert "dozen" in res.reason.lower()

    def test_rejects_removed_except_and_free(self) -> None:
        assert run_rule_checks(
            "Zoe reads 10 pages per day except Sundays.",
            "Zoe reads 10 pages per day.",
        ).status == "rejected"
        assert run_rule_checks(
            "Parking costs $4 per hour, with the first hour free.",
            "Parking costs $4 per hour.",
        ).status == "rejected"

    def test_allows_pair_plural_and_valid_paraphrase(self) -> None:
        orig = "A pair of socks costs $6. How much do 4 pairs cost?"
        var = "One pair of socks costs $6. How much do 4 pair cost?"
        # Note: 'One' vs 'A' changes number count, so keep numeric tokens identical
        var_same = "A pair of socks costs $6. How much do 4 pair cost?"
        assert run_rule_checks(orig, var_same).status == "passed"


class TestDirectionAndComparativeFlips:
    def test_rejects_explicit_antonym_flips(self) -> None:
        cases = [
            ("Omar saved $50 and then earned $30.", "Omar saved $50 and then spent $30."),
            ("Dan has 6 more books than Eva.", "Dan has 6 fewer books than Eva."),
            ("The temperature rose by 7 degrees.", "The temperature dropped by 7 degrees."),
            ("Compute 20 multiplied by 4.", "Compute 20 divided by 4."),
            ("Workers pump in 25 liters.", "Workers pump out 25 liters."),
            ("Store A is 10 miles closer than Store B.", "Store A is 10 miles farther than Store B."),
        ]
        for orig, var in cases:
            res = run_rule_checks(orig, var)
            assert res.status == "rejected", f"Expected rejection for: {orig} -> {var}"

    def test_allows_benign_synonyms(self) -> None:
        assert run_rule_checks(
            "Lucas purchased 4 tickets at $8 each. What is the total cost?",
            "Lucas bought 4 tickets at $8 each. What is the total price?",
        ).status == "passed"
        assert run_rule_checks(
            "Mark saves $20 each week for 5 weeks. How much does he save altogether?",
            "Mark sets aside $20 each week for 5 weeks. How much does he save altogether?",
        ).status == "passed"


class TestMathExpressionStructure:
    def test_rejects_removed_or_moved_parentheses(self) -> None:
        assert run_rule_checks("Evaluate (10 + 4) * 2.", "Evaluate 10 + 4 * 2.").status == "rejected"
        assert run_rule_checks("Evaluate 18 - (6 - 2).", "Evaluate (18 - 6) - 2.").status == "rejected"

    def test_allows_whitespace_changes_in_expression(self) -> None:
        assert run_rule_checks("Evaluate (10 + 4) * 2.", "Evaluate (10+4)*2.").status == "passed"

    def test_ignores_plain_word_problems_without_parenthesized_math(self) -> None:
        assert run_rule_checks(
            "A box contains 15 red balls and 10 blue balls. How many balls?",
            "A carton holds 15 red balls and 10 blue balls. How many balls?",
        ).status == "passed"


class TestFinalQuestionEntityPreservation:
    def test_flags_target_entity_swap_between_existing_names(self) -> None:
        orig = "At camp, Maria runs 5 miles and David runs 8 miles. How many miles does Maria run?"
        var = "At camp, Maria runs 5 miles and David runs 8 miles. How many miles does David run?"
        res = run_rule_checks(orig, var)
        assert res.status == "flagged"
        assert "target entity" in res.reason.lower()

    def test_allows_casing_and_rename_person(self) -> None:
        orig = "At camp, Maria runs 5 miles and David runs 8 miles. How many miles does Maria run?"
        lowercased = orig.lower()
        assert run_rule_checks(orig, lowercased).status == "passed"

        renamed = "At camp, Elena runs 5 miles and David runs 8 miles. How many miles does Elena run?"
        assert run_rule_checks(orig, renamed, twist="rename_person").status == "passed"


class TestTyposTwist:
    ORIGINAL = "Tom walks for 1 hour and rests for 20 minutes. How long is he out?"

    def test_misspelled_unit_passes_only_for_typos(self):
        variant = self.ORIGINAL.replace("hour", "huor")
        assert run_rule_checks(self.ORIGINAL, variant, twist="typos").status == "passed"
        assert run_rule_checks(self.ORIGINAL, variant).status == "rejected"
        assert run_rule_checks(self.ORIGINAL, variant, twist="casing").status == "rejected"

    def test_changed_number_is_still_rejected_for_typos(self):
        variant = self.ORIGINAL.replace("20", "30").replace("hour", "huor")
        result = run_rule_checks(self.ORIGINAL, variant, twist="typos")
        assert result.status == "rejected"
        assert "Numeric quantities mismatch" in result.reason

"""Rule-based mathematical and semantic preservation checks for Module 3."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

PROTECTED_MATH_PHRASES = (
    "more than",
    "less than",
    "fewer than",
    "as many as",
    "times as",
    "half",
    "third",
    "quarter",
    "remainder",
    "remaining",
    "total",
    "altogether",
    "in all",
    "per day",
    "per hour",
    "per week",
    "per year",
    "per dozen",
    "each",
    "every",
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    """Split a question into non-empty sentences while preserving punctuation."""
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]

_ONES = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_SCALES = {
    "hundred": 100,
    "thousand": 1000,
    "million": 1_000_000,
}

_ONES_WORDS = r"one|two|three|four|five|six|seven|eight|nine"
_TEENS_WORDS = r"ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
_TENS_WORDS = r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
_SCALE_WORDS = r"hundred|thousand|million"
_AFTER_SCALE_WORD = r"(?:(?<=hundred)|(?<=thousand)|(?<=million))"
_NUMBER_WORD_PATTERN = (
    rf"\b(?:zero|{_ONES_WORDS}|{_TEENS_WORDS}|{_TENS_WORDS}|{_SCALE_WORDS})"
    r"(?:"
    # as before: "twenty-five", "one hundred", "two thousand three"
    rf"\s*[-\s]\s*(?:{_ONES_WORDS}|{_TENS_WORDS}|{_SCALE_WORDS})"
    # right after a scale word, also "and" and the teens: "one hundred and ten",
    # "two hundred and five", "one thousand fifteen". Elsewhere "and" still separates
    # two numbers ("five and ten").
    rf"|{_AFTER_SCALE_WORD}(?:\s+and)?\s+(?:{_ONES_WORDS}|{_TEENS_WORDS}|{_TENS_WORDS})"
    r")*\b"
)

_WHITESPACE_RE = re.compile(r"\s+")
_DIGIT_RE = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?%?")
_FRACTION_RE = re.compile(r"(?<!\d)(-?\d+)\s*/\s*(\d+)(?!\d)")
_WORD_NUM_RE = re.compile(_NUMBER_WORD_PATTERN, re.IGNORECASE)
_PROPER_NOUN_RE = re.compile(r"(?<!^)(?<![.!?]\s)\b([A-Z][a-z]{2,})\b")
_STRUCTURAL_INDEX_RE = re.compile(r"(?m)^(?:\s*\d+\.\s+|\s*Fact\s+\d+:\s*|\|\s*\d+\s*\|)")

_KNOWN_NON_NAMES = {
    "Janet",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
    "Windows",
    "Given",
    "Consider",
    "Determine",
    "Here",
    "Based",
    "Please",
    "Ignore",
    "During",
    "How",
    "What",
    "When",
    "Where",
    "Why",
    "Which",
    "Then",
    "Next",
    "After",
    "Before",
    "The",
    "She",
    "His",
    "Her",
    "They",
    "Fact",
}

_QUESTION_STARTERS = (
    "how many",
    "how much",
    "what is",
    "what are",
    "what was",
    "what were",
    "find",
    "calculate",
    "determine",
)


@dataclass(frozen=True)
class RuleCheckResult:
    """Outcome of deterministic rule-based validation."""

    passed: bool
    status: str  # "passed" | "flagged" | "rejected"
    reason: str
    details: dict[str, Any]


def _parse_number_words(phrase: str) -> float | None:
    """Convert an English number-word phrase (e.g. 'twenty-five') to a float."""
    tokens = re.split(r"[\s-]+", phrase.strip().lower())
    if not tokens:
        return None

    total = 0
    current = 0
    for tok in tokens:
        if tok == "and":  # "one hundred and ten": "and" joins, it adds nothing
            continue
        if tok in _ONES:
            current += _ONES[tok]
        elif tok in _TENS:
            current += _TENS[tok]
        elif tok == "hundred":
            current = (current or 1) * 100
        elif tok in ("thousand", "million"):
            scale = _SCALES[tok]
            total += (current or 1) * scale
            current = 0
        else:
            return None
    return float(total + current)


def extract_normalized_numbers(text: str) -> Counter[float]:
    """Extract all numeric quantities (digits, fractions, percentages, words) as floats."""
    counts: Counter[float] = Counter()
    cleaned = _STRUCTURAL_INDEX_RE.sub(" ", text)

    # Extract fractions first (e.g. 1/2 -> 0.5) and remove them so digits aren't double-counted
    def _consume_fraction(match: re.Match[str]) -> str:
        num = float(match.group(1))
        den = float(match.group(2))
        if den != 0:
            counts[round(num / den, 6)] += 1
        return " "

    cleaned = _FRACTION_RE.sub(_consume_fraction, cleaned)

    for match in _DIGIT_RE.finditer(cleaned):
        token = match.group(0)
        is_percent = token.endswith("%")
        raw = token.lstrip("$").rstrip("%").replace(",", "")
        if raw.startswith("-$"):
            raw = "-" + raw[2:]
        try:
            val = float(raw)
            if is_percent:
                val = round(val / 100.0, 6)
            counts[val] += 1
        except ValueError:
            continue

    for match in _WORD_NUM_RE.finditer(cleaned):
        val = _parse_number_words(match.group(0))
        if val is not None:
            counts[val] += 1

    return counts


def _extract_question_focus(text: str) -> str:
    """Extract the final question sentence or core interrogative clause."""
    sentences = split_sentences(text)
    for sent in reversed(sentences):
        if "?" in sent:
            return sent.lower().strip()
    return sentences[-1].lower().strip() if sentences else ""


def _question_type(question_sentence: str) -> str | None:
    """Identify the interrogative type of a question sentence."""
    for starter in _QUESTION_STARTERS:
        if starter in question_sentence:
            return starter
    return None


def _extract_proper_nouns(text: str) -> set[str]:
    """Extract mid-sentence capitalized words likely to be person/place names."""
    normalized = re.sub(r"\s+", " ", text.strip())
    return {
        m.group(1)
        for m in _PROPER_NOUN_RE.finditer(normalized)
        if m.group(1) not in _KNOWN_NON_NAMES
    }


def _check_protected_phrases(original: str, variant: str) -> list[str]:
    """Return any protected mathematical relationship phrases missing in variant.

    Runs of whitespace count as one space on both sides, so "per  hour" still has
    "per hour"; a broken phrase such as "per huor" is still missing.
    """
    orig_lower = _WHITESPACE_RE.sub(" ", original.lower())
    var_lower = _WHITESPACE_RE.sub(" ", variant.lower())
    missing = []
    for phrase in PROTECTED_MATH_PHRASES + ("twice", "double", "triple"):
        if phrase in orig_lower and phrase not in var_lower:
            missing.append(phrase)
    return missing


RENAME_TWIST = "rename_person"
TYPOS_TWIST = "typos"
_CAPITALIZED_RE = re.compile(r"\b[A-Z][a-z]+\b")

_UNIT_CANONICAL: dict[str, str] = {
    "meter": "meter",
    "meters": "meter",
    "centimeter": "centimeter",
    "centimeters": "centimeter",
    "kilometer": "kilometer",
    "kilometers": "kilometer",
    "millimeter": "millimeter",
    "millimeters": "millimeter",
    "inch": "inch",
    "inches": "inch",
    "foot": "foot",
    "feet": "foot",
    "mile": "mile",
    "miles": "mile",
    "gram": "gram",
    "grams": "gram",
    "kilogram": "kilogram",
    "kilograms": "kilogram",
    "milligram": "milligram",
    "milligrams": "milligram",
    "pound": "pound",
    "pounds": "pound",
    "ounce": "ounce",
    "ounces": "ounce",
    "liter": "liter",
    "liters": "liter",
    "milliliter": "milliliter",
    "milliliters": "milliliter",
    "second": "second",
    "seconds": "second",
    "minute": "minute",
    "minutes": "minute",
    "hour": "hour",
    "hours": "hour",
    "day": "day",
    "days": "day",
    "week": "week",
    "weeks": "week",
    "month": "month",
    "months": "month",
    "year": "year",
    "years": "year",
    "degree": "degree",
    "degrees": "degree",
    "dollar": "dollar",
    "dollars": "dollar",
    "cent": "cent",
    "cents": "cent",
}
_WORD_TOKEN_RE = re.compile(r"\b[a-z]+\b")

_QUANTITY_CONDITION_CANONICAL: dict[str, str] = {
    "dozen": "dozen",
    "pair": "pair",
    "pairs": "pair",
    "except": "except",
    "free": "free",
}

_DIRECTION_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("gained", "lost"),
    ("rose", "dropped"),
    ("increased", "decreased"),
    ("earned", "spent"),
    ("pump in", "pump out"),
    ("deposited", "withdrew"),
    ("added", "subtracted"),
    ("more", "fewer"),
    ("closer", "farther"),
    ("multiplied by", "divided by"),
)

_MATH_EXPR_TOKEN_RE = re.compile(r"[()+*/]|\s-\s|(?<=\d)-(?=\d)|(?<=\))-(?=\()|(?<=\d)-(?=\()")
_HAS_PARENS_AND_OP_RE = re.compile(r"\([^()]*[+\-*/][^()]*\)")


_DOLLAR_SYMBOL_RE = re.compile(r"\$\s*\d")


def _extract_unit_counts(text: str) -> Counter[str]:
    """Extract canonicalized measurement unit word counts from text.

    Treats currency symbols before digits (e.g. '$2') as equivalent to the
    word 'dollar'/'dollars' so formatting-only rewrites pass. Excludes
    ambiguous English nouns such as 'yard' (backyard vs. 3 feet).
    """
    normalized = _WHITESPACE_RE.sub(" ", text.lower())
    counts: Counter[str] = Counter()
    for match in _WORD_TOKEN_RE.finditer(normalized):
        canonical = _UNIT_CANONICAL.get(match.group(0))
        if canonical is not None:
            counts[canonical] += 1
    dollar_symbols = len(_DOLLAR_SYMBOL_RE.findall(normalized))
    if dollar_symbols:
        counts["dollar"] += dollar_symbols
    return counts


def _extract_quantity_condition_markers(text: str) -> set[str]:
    """Extract canonical multiplier/condition words present in text."""
    normalized = _WHITESPACE_RE.sub(" ", text.lower())
    found: set[str] = set()
    for match in _WORD_TOKEN_RE.finditer(normalized):
        canonical = _QUANTITY_CONDITION_CANONICAL.get(match.group(0))
        if canonical is not None:
            found.add(canonical)
    return found


def _count_phrase(text_lower: str, phrase: str) -> int:
    """Count whole-word/phrase occurrences in lowercased, whitespace-normalized text."""
    return len(re.findall(rf"\b{re.escape(phrase)}\b", text_lower))


def _check_direction_flips(original: str, variant: str) -> str | None:
    """Detect explicit arithmetic-direction or comparative antonym reversals.

    Only triggers when one side of a known antonym pair disappears (or drops)
    while its opposite increases in count, avoiding false positives on harmless
    synonyms such as 'purchased' -> 'bought' or 'saves' -> 'sets aside'.
    """
    orig_lower = _WHITESPACE_RE.sub(" ", original.lower())
    var_lower = _WHITESPACE_RE.sub(" ", variant.lower())
    for a, b in _DIRECTION_ANTONYM_PAIRS:
        orig_a, var_a = _count_phrase(orig_lower, a), _count_phrase(var_lower, a)
        orig_b, var_b = _count_phrase(orig_lower, b), _count_phrase(var_lower, b)
        if orig_a > var_a and var_b > orig_b:
            return f"Arithmetic direction/comparative flipped from '{a}' to '{b}'."
        if orig_b > var_b and var_a > orig_a:
            return f"Arithmetic direction/comparative flipped from '{b}' to '{a}'."
    return None


def _check_math_expression_structure(original: str, variant: str) -> str | None:
    """Detect changes to explicit arithmetic operator/parentheses structure.

    Only activates when the original question contains parenthesized arithmetic.
    """
    if not _HAS_PARENS_AND_OP_RE.search(original):
        return None
    orig_tokens = [tok.strip() for tok in _MATH_EXPR_TOKEN_RE.findall(original)]
    var_tokens = [tok.strip() for tok in _MATH_EXPR_TOKEN_RE.findall(variant)]
    if orig_tokens != var_tokens:
        return (
            f"Mathematical expression structure changed: "
            f"original={orig_tokens}, variant={var_tokens}."
        )
    return None


def _extract_final_question_entities(full_text: str) -> set[str]:
    """Extract lowercased proper-noun entities referenced in the final question.

    Matches case-insensitively against proper nouns found anywhere in the
    question so casing twists ('Alice' -> 'alice') remain valid.
    """
    known_entities = {name.lower() for name in _extract_proper_nouns(full_text)}
    if not known_entities:
        return set()
    final_q = _extract_question_focus(full_text)
    words = set(_WORD_TOKEN_RE.findall(final_q))
    return known_entities & words


def _check_rename(original: str, variant: str, numbers: Counter[float]) -> RuleCheckResult:
    """A rename must remove a capitalised name of the original and bring in a new one.

    Compared case-insensitively against all words, so a capitalised word that is still
    in the variant (only moved, or lowercased) does not count as removed.
    """
    orig_words = set(re.findall(r"[a-z]+", original.lower()))
    var_words = set(re.findall(r"[a-z]+", variant.lower()))
    removed = sorted({w for w in _CAPITALIZED_RE.findall(original) if w.lower() not in var_words})
    added = sorted({w for w in _CAPITALIZED_RE.findall(variant) if w.lower() not in orig_words})
    if not removed or not added:
        problem = "no name of the original was removed" if not removed else "no new name appears"
        return RuleCheckResult(
            passed=False,
            status="flagged",
            reason=f"rename_person check failed: {problem} (removed: {removed}, added: {added}); requires human review.",
            details={"removed_names": removed, "added_names": added},
        )
    return RuleCheckResult(
        passed=True,
        status="passed",
        reason=f"All rule checks passed; rename_person replaced {', '.join(removed)} with {', '.join(added)}.",
        details={"numbers": dict(numbers), "removed_names": removed, "added_names": added},
    )


def run_rule_checks(
    original_question: str,
    variant_question: str,
    *,
    is_stress_test: bool = False,
    twist: str | None = None,
) -> RuleCheckResult:
    """Run deterministic mathematical and semantic preservation checks.

    ``twist`` is the variant's twist name. For ``rename_person`` the "name kept"
    check is replaced by a rename check: the old name is gone and a new one appears.
    For ``typos`` the checks that need exactly spelled words (2b, 2c, 2d, 4b) are
    skipped: a misspelled "huor" is still an hour.
    """
    check_spelled_words = twist != TYPOS_TWIST
    orig_nums = extract_normalized_numbers(original_question)
    var_nums = extract_normalized_numbers(variant_question)

    # 1. Number and quantity preservation
    if is_stress_test:
        # Stress tests may add irrelevant context, but must not lose or alter
        # any original numeric quantities.
        missing_nums = orig_nums - var_nums
        extra_nums = var_nums - orig_nums
        if missing_nums:
            return RuleCheckResult(
                passed=False,
                status="rejected",
                reason=f"Stress-test variant dropped or altered original numbers: {dict(missing_nums)}.",
                details={"missing_numbers": dict(missing_nums), "extra_numbers": dict(extra_nums)},
            )
        if extra_nums:
            return RuleCheckResult(
                passed=False,
                status="rejected",
                reason=(
                    "Stress-test variant introduced extra numeric quantities that may "
                    f"alter the mathematical problem: {dict(extra_nums)}."
                ),
                details={"extra_numbers": dict(extra_nums)},
            )
    else:
        if orig_nums != var_nums:
            return RuleCheckResult(
                passed=False,
                status="rejected",
                reason=(
                    f"Numeric quantities mismatch: original={dict(orig_nums)}, "
                    f"variant={dict(var_nums)}."
                ),
                details={"original_numbers": dict(orig_nums), "variant_numbers": dict(var_nums)},
            )

    # 2. Protected mathematical relationship phrases
    missing_phrases = _check_protected_phrases(original_question, variant_question)
    if missing_phrases:
        return RuleCheckResult(
            passed=False,
            status="rejected",
            reason=f"Protected mathematical relationship phrase(s) missing: {', '.join(missing_phrases)}.",
            details={"missing_phrases": missing_phrases},
        )

    # 2b. Unit multiset preservation (singular/plural canonicalized)
    orig_units = _extract_unit_counts(original_question)
    var_units = _extract_unit_counts(variant_question)
    if check_spelled_words and is_stress_test:
        missing_units = orig_units - var_units
        if missing_units:
            return RuleCheckResult(
                passed=False,
                status="rejected",
                reason=f"Stress-test variant dropped or changed measurement unit(s): {dict(missing_units)}.",
                details={"missing_units": dict(missing_units)},
            )
    elif check_spelled_words and orig_units != var_units:
        return RuleCheckResult(
            passed=False,
            status="rejected",
            reason=f"Measurement unit mismatch: original={dict(orig_units)}, variant={dict(var_units)}.",
            details={"original_units": dict(orig_units), "variant_units": dict(var_units)},
        )

    # 2c. Quantity multiplier & condition-word preservation
    orig_markers = _extract_quantity_condition_markers(original_question)
    var_markers = _extract_quantity_condition_markers(variant_question)
    missing_markers = sorted(orig_markers - var_markers)
    if check_spelled_words and missing_markers:
        return RuleCheckResult(
            passed=False,
            status="rejected",
            reason=f"Multiplier/condition word(s) missing: {', '.join(missing_markers)}.",
            details={"missing_markers": missing_markers},
        )

    # 2d. Arithmetic-direction & comparative antonym flip check
    direction_error = _check_direction_flips(original_question, variant_question)
    if check_spelled_words and direction_error is not None:
        return RuleCheckResult(
            passed=False,
            status="rejected",
            reason=direction_error,
            details={"check": "direction_antonym_flip"},
        )

    # 2e. Explicit mathematical expression & parentheses structure check
    expr_error = _check_math_expression_structure(original_question, variant_question)
    if expr_error is not None:
        return RuleCheckResult(
            passed=False,
            status="rejected",
            reason=expr_error,
            details={"check": "math_expression_structure"},
        )

    # 3. Final question / interrogative preservation
    orig_q = _extract_question_focus(original_question)
    var_q = _extract_question_focus(variant_question)
    orig_q_type = _question_type(orig_q)
    var_q_type = _question_type(var_q)
    if orig_q_type and var_q_type and orig_q_type != var_q_type:
        # Allow equivalent question phrasings
        equiv_much = orig_q_type == "how much" and "amount" in var_q
        equiv_many = orig_q_type == "how many" and "number of" in var_q
        if not (equiv_much or equiv_many):
            return RuleCheckResult(
                passed=False,
                status="rejected",
                reason=f"Final question type changed from '{orig_q_type}' to '{var_q_type}'.",
                details={"original_question_type": orig_q_type, "variant_question_type": var_q_type},
            )

    # 4. Proper noun / entity consistency
    if twist == RENAME_TWIST:
        return _check_rename(original_question, variant_question, orig_nums)

    # A name counts as kept when the same word is still in the variant, in any case:
    # a casing twist writes "wendi" for "Wendi" and keeps the entity.
    orig_names = _extract_proper_nouns(original_question)
    var_words = set(re.findall(r"[a-z]+", variant_question.lower()))
    missing_names = sorted(name for name in orig_names if name.lower() not in var_words)
    if missing_names:
        return RuleCheckResult(
            passed=False,
            status="flagged",
            reason=f"Entity/name difference detected (missing: {', '.join(missing_names)}); requires human review.",
            details={"missing_names": missing_names},
        )

    # 4b. Final-question entity preservation (catches target swap between existing entities)
    if check_spelled_words and not is_stress_test:
        orig_q_entities = _extract_final_question_entities(original_question)
        var_q_entities = _extract_final_question_entities(variant_question)
        if orig_q_entities and var_q_entities and orig_q_entities != var_q_entities:
            return RuleCheckResult(
                passed=False,
                status="flagged",
                reason=(
                    f"Final question target entity changed: "
                    f"original={sorted(orig_q_entities)}, variant={sorted(var_q_entities)}; "
                    "requires human review."
                ),
                details={
                    "original_question_entities": sorted(orig_q_entities),
                    "variant_question_entities": sorted(var_q_entities),
                },
            )

    return RuleCheckResult(
        passed=True,
        status="passed",
        reason="All rule-based mathematical, relationship, and question checks passed.",
        details={"numbers": dict(orig_nums)},
    )

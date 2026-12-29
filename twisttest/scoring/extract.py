"""Extract and compare the final numeric answer in a model response."""
import re
from decimal import Decimal, InvalidOperation

ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
NUMBER = re.compile(
    r"(?<![\w.])[+-]?\s*\$?\s*"
    r"(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)%?(?![\w])"
)
# The Arabic comma (U+060C) counts as a thousands separator only between two digits;
# GROUPED below then still rejects improper grouping such as "٣،٥".
ARABIC_COMMA_IN_NUMBER = re.compile(r"(?<=\d)\u060c(?=\d)")
ANSWER_LINE = re.compile(r"^\s*Answer\s*:\s*(.*?)\s*$", re.IGNORECASE)


def _numbers(text: str) -> list[str]:
    normalized = text.translate(ARABIC_INDIC).replace("٫", ".").replace("٬", ",")
    return [
        match.group(0).replace(",", "").replace("$", "").replace(" ", "").removesuffix("%")
        for match in NUMBER.finditer(normalized)
    ]


# A looser number than NUMBER: any comma between digits is kept inside the token,
# so that a badly grouped number (3,5 or 5,00) is seen whole and can be rejected.
TOKEN = re.compile(
    r"(?<![\w.,])(?P<sign>[+-]?)\s*\$?\s*(?P<digits>\d+(?:,\d+)*(?:\.\d+)?|\.\d+)%?(?![\w])"
)
GROUPED = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?")
DASH = "-–—"  # hyphen, en dash, em dash
# Right after a token: "/2" (fraction), "-50", " - 50", "–50", " to 50" (range).
JOINED_AFTER = re.compile(rf"\s*(?:/|[{DASH}]|to\b)\s*[+-]?\$?\s*\.?\d", re.IGNORECASE)
# Right before a token: "1/" (fraction), "40-", "40 - ", "40–", "40 to " (range).
JOINED_BEFORE = re.compile(rf"\d%?\s*(?:/|[{DASH}]|\bto)\s*\$?\s*$", re.IGNORECASE)
DIGIT_BEFORE = re.compile(r"\d%?\s*$")


def _tokens(text: str) -> list[tuple[str | None, re.Match]]:
    """Every numeric token as (value, match); value is None when the token is ambiguous:
    a badly grouped comma number, or part of a fraction or a range."""
    tokens = []
    for match in TOKEN.finditer(text):
        digits, sign = match.group("digits"), match.group("sign")
        before, after = text[: match.start()], text[match.end():]
        ambiguous = (
            ("," in digits and not GROUPED.fullmatch(digits))
            or JOINED_AFTER.match(after) is not None
            or JOINED_BEFORE.search(before) is not None
            # "40 - 50": the minus belongs to a range, not to the number.
            or (sign == "-" and DIGIT_BEFORE.search(before) is not None)
        )
        tokens.append((None if ambiguous else sign + digits.replace(",", ""), match))
    return tokens


def _same_value(values: list[str]) -> bool:
    try:
        return len({Decimal(value) for value in values}) == 1
    except InvalidOperation:
        return False


def extract(text: str) -> str | None:
    """The final number as an ASCII string, or None when there is none or it is ambiguous.

    If a line starts with "Answer:", only the last such line is read (no number there
    gives None). If that line has "=", only the text after the last "=" is read. Only when
    there is no Answer line at all, the last number in the text. Fractions, ranges, badly
    grouped commas (ASCII, U+066C or U+060C), and an Answer line holding more than one
    distinct number give None: never guess.
    """
    normalized = text.translate(ARABIC_INDIC).replace("٫", ".").replace("٬", ",")
    normalized = ARABIC_COMMA_IN_NUMBER.sub(",", normalized)
    answer_lines = [
        match.group(1)
        for line in normalized.splitlines()
        if (match := ANSWER_LINE.match(line)) is not None
    ]
    if answer_lines:
        # The model gave an Answer line: only that line counts, never an earlier number.
        line = answer_lines[-1]
        if "=" in line:
            # "Answer: 2 + 1 = 3 bolts": the result is what follows the last "=".
            line = line.rsplit("=", 1)[1]
        values = [value for value, _ in _tokens(line)]
        if not values or None in values or not _same_value(values):
            return None
        return values[-1]

    tokens = _tokens(normalized)
    return tokens[-1][0] if tokens else None


def is_correct(extracted: str | None, answer: str) -> bool | None:
    if extracted is None:
        return None

    extracted_numbers = _numbers(str(extracted))
    expected_numbers = _numbers(str(answer))
    if not extracted_numbers:
        raise ValueError(f"Extracted answer contains no number: {extracted!r}")
    if not expected_numbers:
        raise ValueError(f"Expected answer contains no number: {answer!r}")
    try:
        return Decimal(extracted_numbers[-1]) == Decimal(expected_numbers[-1])
    except InvalidOperation as error:
        raise ValueError("Extracted or expected answer is not a valid decimal") from error

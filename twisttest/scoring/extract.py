"""Extract and compare the final numeric answer in a model response."""
import re
from decimal import Decimal, InvalidOperation

ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
NUMBER = re.compile(
    r"(?<![\w.])[+-]?\s*\$?\s*"
    r"(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)%?(?![\w])"
)
ANSWER_LINE = re.compile(r"^\s*Answer\s*:\s*(.*?)\s*$", re.IGNORECASE)


def _numbers(text: str) -> list[str]:
    normalized = text.translate(ARABIC_INDIC).replace("٫", ".").replace("٬", ",")
    return [
        match.group(0).replace(",", "").replace("$", "").replace(" ", "").removesuffix("%")
        for match in NUMBER.finditer(normalized)
    ]


def extract(text: str) -> str | None:
    normalized = text.translate(ARABIC_INDIC).replace("٫", ".").replace("٬", ",")
    answer_lines = [
        match.group(1)
        for line in normalized.splitlines()
        if (match := ANSWER_LINE.match(line)) is not None
    ]
    if answer_lines:
        answer_numbers = _numbers(answer_lines[-1])
        if answer_numbers:
            return answer_numbers[-1]

    numbers = _numbers(normalized)
    return numbers[-1] if numbers else None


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

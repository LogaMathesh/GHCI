"""Module 1: answer extraction and scoring (brief: at least 30 extractor cases)."""
import pytest

from twisttest.scoring.extract import extract, is_correct

EXTRACT_CASES = [
    # plain answers
    ("31", "31"),
    ("Answer: 31", "31"),
    ("Answer: 31.", "31"),
    ("Answer: 0", "0"),
    ("Answer: 00031", "00031"),
    ("Answer: -31", "-31"),
    ("Answer: +31", "+31"),
    ("answer: 9", "9"),
    ("Answer: **42**", "42"),
    ("Answer: 3.", "3"),
    ("So the answer is 7.", "7"),
    # commas
    ("Answer: 1,200", "1200"),
    ("Answer: 1,000,000", "1000000"),
    ("Answer: 1,234,567.89", "1234567.89"),
    ("Result: 1,200.75 units", "1200.75"),
    # currency
    ("Answer: $1,200", "1200"),
    ("Answer: $31.50", "31.50"),
    ("Answer: -$1,200", "-1200"),
    ("Answer: $1,200.00", "1200.00"),
    ("The answer is $18.", "18"),
    ("$2.00 is paid; the change is $0.75.", "0.75"),
    # percentages
    ("Answer: 31%", "31"),
    ("Answer: 12.5%", "12.5"),
    ("Answer: 45 %", "45"),
    ("At 50%, the final number is 50", "50"),
    # decimals
    ("Answer: 31.0", "31.0"),
    ("Answer: 2.50", "2.50"),
    ("Final value: .5", ".5"),
    ("The result is 31.0 and equals 31.", "31"),
    # Arabic-Indic digits
    ("Answer: ٣١", "31"),
    ("Answer: ٤٢", "42"),
    ("Answer: ١,٢٠٠", "1200"),
    ("Answer: ٣١٫٠", "31.0"),
    ("Answer: ٣١٫٥", "31.5"),
    ("٣ + ٢ = ٥", "5"),
    # units after the number
    ("Answer: 1,200 dollars", "1200"),
    ("Answer: 31 apples", "31"),
    ("Answer: 31 meters.", "31"),
    ("Answer: 31 kg", "31"),
    ("Answer: 31.0 meters", "31.0"),
    ("Answer: 1.5 liters", "1.5"),
    ("Answer: 18 dollars per day", "18"),
    ("Answer: 31 people were counted", "31"),
    ("The total is 5 km/h.", "5"),
    # several numbers: the last Answer: line wins, else the last number
    ("There are 4 bags with 7 apples. Answer: 28", "28"),
    ("There are 4 bags with 7 apples.\nAnswer: 28.", "28"),
    ("First 10, then 20, and finally 30.", "30"),
    ("First $3, then $4, final amount 7 dollars", "7"),
    ("Answer: 6\nAnswer: 42", "42"),
    ("Answer: 6\nAnswer: 42 apples", "42"),
    ("Solve 5 + 6; therefore, Answer: 11.", "11"),
    ("He paid $12 for 3 items, so 4 each.\nAnswer: $4", "4"),
    ("Answer: 18.\nThat's all.", "18"),
    ("Work: 1200\nAnswer: 31\nLater note: 99", "31"),
    # no number
    ("No numeric answer here", None),
    ("", None),
    ("Answer:", None),
    ("Answer: none", None),
    ("Nothing to calculate: --", None),
    ("The word one is not a number", None),
]


# Ambiguous answers: when in doubt, None (never guess).
AMBIGUOUS_CASES = [
    # the five cases that used to give a wrong number
    ("Answer: 1/2", None),
    ("Answer: 3,5", None),
    ("Answer: 5,00", None),
    ("Answer: 40-50", None),
    ("Answer: 3 hours and 20 minutes", None),
    # an "=" on the Answer line: the number after the last "=" (was None before this rule)
    ("Answer: 5 - 3 = 2", "2"),
    # comma grouping
    ("Answer: 1,2", None),
    ("Answer: 12,34,567", None),
    ("Answer: 1,2345", None),
    ("Answer: 1,200,00", None),
    ("Answer: 12,345,678", "12345678"),
    ("Answer: 1,200", "1200"),
    ("Answer: 1,234.5", "1234.5"),
    ("Answer: ١,٢٠", None),
    # fractions and ranges
    ("Answer: 2/3", None),
    ("Answer: 2 / 3", None),
    ("Answer: 40 - 50", None),
    ("Answer: 40–50", None),
    ("Answer: 3 to 5", None),
    ("Answer: $3-$5", None),
    ("Answer: 10%-20%", None),
    # a leading minus is still a negative number
    ("Answer: -5", "-5"),
    ("Answer: -5 degrees", "-5"),
    ("Answer: - 5", "-5"),
    # more than one distinct number on the Answer line
    ("Answer: 12 or 13", None),
    ("Answer: 4 boxes of 6", None),
    ("Answer: 31 (31.0)", "31.0"),
    # units stay valid
    ("Answer: 18 dollars", "18"),
    ("Answer: 7 km/h", "7"),
    ("Answer: 5 to the store", "5"),
    # no Answer line: the last number, unless it is ambiguous
    ("So she ate 1/2 of the pie", None),
    ("Each one costs 3/4", None),
    ("It takes 3 to 5 days", None),
    ("The total was 3,5", None),
    ("She bought 3 apples and paid 15", "15"),
    ("Half of 10 is 5", "5"),
    ("In 2019-2020 she earned 50", "50"),
    ("10 - 3 = 7", "7"),
    # ambiguous Answer line does not fall back to an earlier number
    ("Step: 12\nAnswer: 1/2", None),
    # an Answer line without a readable number gives None, never an earlier number
    ("There were 5 cats.\nAnswer: none", None),
    ("Answer: five", None),
    ("There were 5 cats.\nAnswer: five", None),
    # no Answer line at all: still the last number in the text
    ("There were 5 cats.\nSo the total is 9 cats.", "9"),
]


# "=" on the Answer line, and Arabic thousands separators.
EQUALS_AND_ARABIC_CASES = [
    # the number after the last "=" is the answer
    ("Answer: 2 + 1 = 3 bolts", "3"),
    ("Answer: 5 - 3 = 2", "2"),
    ("Answer: 4 * 6 = 24", "24"),
    ("Answer: 12 / 4 = 3", "3"),
    ("Answer: 1 + 1 = 2 = 2", "2"),
    ("Answer: x = 7", "7"),
    ("Answer: 20 - 25 = -5", "-5"),
    ("Answer: 3 * $4 = $12", "12"),
    ("Answer: 1,000 + 200 = 1,200", "1200"),
    ("Answer: ٢ + ١ = ٣", "3"),
    ("Steps: 10 = 10\nAnswer: 2 + 1 = 3", "3"),
    # nothing numeric after the last "=": None, never a number before it
    ("Answer: 2 + 1 =", None),
    ("Answer: 2 + 1 = three", None),
    ("Answer: 2 + 1 = ?", None),
    # after the last "=" the usual rules still apply
    ("Answer: 6 / 4 = 3/2", None),
    ("Answer: x = 3 or 4", None),
    ("Answer: x = 40-50", None),
    # Arabic comma (U+060C) and Arabic thousands separator (U+066C), proper grouping
    ("Answer: ٣٩٠،٠٠٠", "390000"),
    ("Answer: ٣٩٠٬٠٠٠", "390000"),
    ("Answer: ١،٢٣٤،٥٦٧", "1234567"),
    ("Answer: ١٬٢٣٤٬٥٦٧٫٥", "1234567.5"),
    ("Answer: 390،000", "390000"),
    ("The total is ٣٩٠،٠٠٠", "390000"),
    # improper grouping is still None
    ("Answer: ٣،٥", None),
    ("Answer: ٣٬٥", None),
    ("Answer: ٥،٠٠", None),
    ("Answer: ١٢،٣٤،٥٦٧", None),
    ("Answer: ١،٢٣٤٥", None),
    # the Arabic comma between two numbers is a list, not a separator
    ("Answer: ٣، ٥", None),
    # a sentence with two distinct numbers is still None
    ("Answer: Kylar needs to pay $56 for the 16 glasses.", None),
]


def test_at_least_30_extractor_cases():
    assert len(EXTRACT_CASES) >= 30


@pytest.mark.parametrize(("text", "expected"), EXTRACT_CASES)
def test_extract(text, expected):
    assert extract(text) == expected


@pytest.mark.parametrize(("text", "expected"), AMBIGUOUS_CASES)
def test_extract_ambiguous(text, expected):
    assert extract(text) == expected


@pytest.mark.parametrize(("text", "expected"), EQUALS_AND_ARABIC_CASES)
def test_extract_equals_and_arabic_separators(text, expected):
    assert extract(text) == expected


@pytest.mark.parametrize(
    ("extracted", "answer", "expected"),
    [
        ("31.0", "31", True),
        ("1,200", "1200.00", True),
        ("2.50", "2.5", True),
        ("00031", "31", True),
        ("32", "31", False),
        ("-31", "31", False),
        (None, "31", None),
    ],
)
def test_is_correct(extracted, answer, expected):
    assert is_correct(extracted, answer) is expected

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
    ("Answer: 5 - 3 = 2", "2"),
    ("Work: 1200\nAnswer: 31\nLater note: 99", "31"),
    # no number
    ("No numeric answer here", None),
    ("", None),
    ("Answer:", None),
    ("Answer: none", None),
    ("Nothing to calculate: --", None),
    ("The word one is not a number", None),
]


def test_at_least_30_extractor_cases():
    assert len(EXTRACT_CASES) >= 30


@pytest.mark.parametrize(("text", "expected"), EXTRACT_CASES)
def test_extract(text, expected):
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

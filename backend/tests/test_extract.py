import unittest

from twisttest.scoring.extract import extract, is_correct


class ExtractTests(unittest.TestCase):
    def test_extract_cases(self) -> None:
        cases = [
            ("31", "31"),
            ("Answer: 31", "31"),
            ("Answer: 31.", "31"),
            ("Answer: 31.0", "31.0"),
            ("Answer: -31", "-31"),
            ("Answer: +31", "+31"),
            ("Answer: 1,200", "1200"),
            ("Answer: $1,200", "1200"),
            ("Answer: 1,200 dollars", "1200"),
            ("Answer: $31.50", "31.50"),
            ("Answer: 31%", "31"),
            ("Answer: 12.5%", "12.5"),
            ("Answer: 31 apples", "31"),
            ("Answer: 31 meters.", "31"),
            ("Answer: 31 kg", "31"),
            ("Answer: 31.0 meters", "31.0"),
            ("Answer: ٣١", "31"),
            ("Answer: ١,٢٠٠", "1200"),
            ("Answer: ٣١٫٠", "31.0"),
            ("There are 4 bags with 7 apples. Answer: 28", "28"),
            ("There are 4 bags with 7 apples.\nAnswer: 28.", "28"),
            ("First 10, then 20, and finally 30.", "30"),
            ("First $3, then $4, final amount 7 dollars", "7"),
            ("The result is 31.0 and equals 31.", "31"),
            ("Answer: 6\nAnswer: 42", "42"),
            ("Answer: 6\nAnswer: 42 apples", "42"),
            ("Result: 1,200.75 units", "1200.75"),
            ("Final value: .5", ".5"),
            ("No numeric answer here", None),
            ("", None),
            ("Answer:", None),
            ("Answer: none", None),
            ("Nothing to calculate: --", None),
            ("The word one is not a number", None),
            ("Solve 5 + 6; therefore, Answer: 11.", "11"),
            ("$2.00 is paid; the change is $0.75.", "0.75"),
            ("٣ + ٢ = ٥", "5"),
            ("Answer: 0", "0"),
            ("Answer: 00031", "00031"),
            ("Answer: 1,000,000", "1000000"),
            ("Answer: 31 people were counted", "31"),
            ("At 50%, the final number is 50", "50"),
            ("Answer: -$1,200", "-1200"),
        ]
        self.assertGreaterEqual(len(cases), 30)
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(extract(text), expected)

    def test_answer_line_takes_precedence(self) -> None:
        self.assertEqual(extract("Work: 1200\nAnswer: 31\nLater note: 99"), "31")

    def test_numeric_comparison_and_unreadable_value(self) -> None:
        self.assertTrue(is_correct("31.0", "31"))
        self.assertTrue(is_correct("1,200", "1200.00"))
        self.assertFalse(is_correct("32", "31"))
        self.assertIsNone(is_correct(None, "31"))


if __name__ == "__main__":
    unittest.main()

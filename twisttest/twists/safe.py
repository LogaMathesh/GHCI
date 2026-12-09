"""Safe twists: harder to read, same numbers, same answer."""
from __future__ import annotations

import re

from num2words import num2words

from .base import Item, RuleTwist, share_of

# Words that carry a quantity. A typo in one of these could change the problem.
QUANTITY_WORDS = frozenset("""
zero none one two three four five six seven eight nine ten eleven twelve thirteen fourteen
fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty
ninety hundred hundreds thousand thousands million millions billion billions
first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth
thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth
thirtieth fortieth fiftieth sixtieth seventieth eightieth ninetieth hundredth thousandth
half halves third thirds fourths fifths sixths sevenths eighths ninths tenths
quarter quarters once twice thrice double doubled doubles triple tripled triples
quadruple quadrupled single pair pairs dozen dozens couple score percent percentage
each every per all both total totals altogether whole entire remainder remaining rest
more less fewer most least many much times another
""".split())

ASCII_TO_ARABIC = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


class Typos(RuleTwist):
    name = "typos"
    dial = True
    default_strength = 0.1

    def rewrite(self, item: Item, strength: float, seed: int) -> str | None:
        question = item.question
        words = []  # (start, word, swappable positions)
        for token in re.finditer(r"\S+", question):
            if any(char.isdigit() for char in token.group()):
                continue
            for match in re.finditer(r"[^\W\d_]+", token.group()):
                word = match.group()
                if len(word) < 4 or word.lower() in QUANTITY_WORDS:
                    continue
                # Inner letters only, and the two must differ or nothing changes.
                swaps = [i for i in range(1, len(word) - 2) if word[i] != word[i + 1]]
                if swaps:
                    words.append((token.start() + match.start(), word, swaps))
        rng = self.rng(item, seed)
        # Fix every word's typo before choosing words, so strengths nest.
        edits = [(start, word, rng.choice(swaps)) for start, word, swaps in words]
        rng.shuffle(edits)
        chars = list(question)
        for start, _word, i in edits[: share_of(strength, len(edits))]:
            a, b = start + i, start + i + 1
            chars[a], chars[b] = chars[b], chars[a]
        return "".join(chars)


# A whole whitespace token that is one plain integer plus ordinary punctuation.
PLAIN_INTEGER = re.compile(
    r"""(?P<lead>[("'“‘]*)(?P<number>\d{1,3}(?:,\d{3})+|\d+)(?P<tail>[)"'”’.,;:?!]*)"""
)
MONTHS = frozenset(
    "january february march april may june july august september october november december "
    "jan feb mar apr jun jul aug sep sept oct nov dec".split()
)
CURRENCY = ("$", "€", "£", "¥", "₹")
# Words after a number that merge with it into one value, or mark a percentage.
MERGING = frozenset("hundred thousand million billion trillion percent percentage % pct".split())
YEAR_CUES = frozenset("in since year during until".split())


def _word(token: str) -> str:
    return token.strip("()\"'“”‘’.,;:?!").lower()


class DigitsAsWords(RuleTwist):
    name = "digits_as_words"

    def rewrite(self, item: Item, strength: float, seed: int) -> str | None:
        """Convert every integer, or none: one unsafe number rejects the question."""
        question = item.question
        tokens = list(re.finditer(r"\S+", question))
        replacements = []
        for index, token in enumerate(tokens):
            text = token.group()
            if not any(char.isdigit() for char in text):
                continue
            match = PLAIN_INTEGER.fullmatch(text)
            if match is None:  # decimal, money, %, ordinal, fraction, time, range, ...
                return None
            digits = match["number"]
            value = int(digits.replace(",", ""))
            if value > 999_999 or (len(digits) > 1 and digits.startswith("0")):
                return None
            before = tokens[index - 1].group() if index else ""
            after = tokens[index + 1].group() if index + 1 < len(tokens) else ""
            if before.endswith(CURRENCY) or after.startswith(CURRENCY + ("%",)):
                return None
            if _word(after) in MERGING or _word(after) == "per" and index + 2 < len(tokens) \
                    and _word(tokens[index + 2].group()) == "cent":
                return None
            # "May" is also a verb, so months only count when capitalised.
            if any(t[:1].isupper() and _word(t) in MONTHS for t in (before, after)):
                return None
            looks_like_year = len(digits) == 4 and 1800 <= value <= 2100
            if looks_like_year and _word(before) in YEAR_CUES:
                return None
            words = num2words(value, lang="en").replace(",", "")
            preceding = question[: token.start()].rstrip()
            if not match["lead"] and (not preceding or preceding.endswith((".", "?", "!"))):
                words = words[0].upper() + words[1:]
            replacements.append((token.start() + match.start("number"),
                                 token.start() + match.end("number"), words))
        for start, end, words in reversed(replacements):
            question = question[:start] + words + question[end:]
        return question


class ArabicDigits(RuleTwist):
    name = "arabic_digits"

    def rewrite(self, item: Item, strength: float, seed: int) -> str | None:
        return item.question.translate(ASCII_TO_ARABIC)

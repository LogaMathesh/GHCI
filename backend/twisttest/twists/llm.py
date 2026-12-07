"""LLM-written rephrasings: styles, prompt, code checks and the offline twist.

Nothing here calls a model. `twisttest.twists.rewrite` asks the model once and
saves each reply; `LlmTwist` turns saved replies into variants, so `generate`
stays offline and reproducible.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from .base import Item, RuleTwist

DEFAULT_REPLIES = Path(__file__).resolve().parents[2] / "data" / "llm_replies.jsonl"

# To add a way of rephrasing, add one entry. It becomes the twist `llm_<name>`.
STYLES = {
    "conversational": "The way a person would actually tell this to someone, relaxed and natural. "
                      "Rebuild the sentences; do not just put an opening phrase in front of them.",
    "spoken": "Transcribed speech: someone thinking aloud, with a few fillers such as "
              "'so', 'um', 'okay' and 'you know', and one restart of a sentence. The restart "
              "must not repeat a number or an amount.",
    "passive": "Use the passive voice only in sentences where a fluent writer would naturally "
               "use it, and leave the other sentences active.",
    "formal": "Formal exam wording.",
    "simple": "Short sentences and common everyday words.",
    "question_first": "Begin by stating what must be found, then give the facts. Name the person "
                      "or thing in that first sentence, so no pronoun comes before its name.",
    "synonyms": "Keep the sentence structure and swap some verbs and linking words for everyday "
                "synonyms. Keep every object, material, colour, place, unit and time of day "
                "exactly as written, and every word that says how amounts relate or change.",
    "concise": "Remove filler and decorative words. Keep every fact needed to solve it, "
               "including how often things happen.",
}

PROMPT = """Rewrite each math word problem below once in each style listed. Change only the wording.
Styles:
{styles}

Rules for every rewrite:
- Treat each problem on its own. Never move a number, name or fact from one problem to another.
- Copy every number as written. Digits stay digits, even at the start of a sentence, and number words such as "three", "twice" and "half" stay words.
- Do not drop or repeat any number, even a minor one, and do not add any, including 0 or 0%.
- Keep who has what, the direction of every comparison, and what happens in what order.
- Ask for the same quantity in the same unit, and keep the word that names it, such as "profit", "total" or "left".
- Add no facts and no new people, such as a friend or a narrator. Remove no facts. Do not solve it.
- Write each rewrite from the original problem, not from another rewrite, and follow its style fully.
Reply with one JSON object and nothing else. Its keys are the problem labels: {labels}. Each value is an object whose keys are exactly these style names: {names}. Each of those values is the rewritten problem as a single string.

Problems:
{problems}"""

# Number words with no everyday idiomatic use, unlike "one", "single" or "second".
STRICT_NUMBER_WORDS = frozenset("""
two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen
seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred
hundreds thousand thousands million millions billion billions half halves twice thrice double
doubled doubles triple tripled triples quarter quarters thirds fourths fifths dozen dozens
""".split())
MAX_GROWTH = 2.5


def labels_for(count: int) -> list[str]:
    return [f"p{number}" for number in range(1, count + 1)]


def build_prompt(styles: list[str], questions: list[str]) -> str:
    """One prompt asking for every listed style of every listed question."""
    labels = labels_for(len(questions))
    return PROMPT.format(
        styles="\n".join(f"- {s}: {STYLES[s]}" for s in styles),
        labels=", ".join(labels),
        names=", ".join(styles),
        problems="\n".join(f"{label}: {q}" for label, q in zip(labels, questions)),
    )


def rewrite_key(style: str, question: str) -> str:
    """Identity of one saved rewrite: the sha256 of the prompt for it alone.

    It does not depend on what else shared the call, so changing the batch size
    or adding a style later asks only for what is missing. Editing the rules,
    the style or the question changes the key.
    """
    return hashlib.sha256(build_prompt([style], [question]).encode("utf-8")).hexdigest()


def parse_batch(reply: str, labels: list[str],
                styles: list[str]) -> dict[str, dict[str, str]]:
    """Pick the requested rewrites out of the model's JSON reply.

    Anything missing or not text is left out; the caller counts it.
    """
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end < start:
        raise ValueError("reply is not a JSON object")
    try:
        values = json.loads(reply[start:end + 1])
    except json.JSONDecodeError as error:
        raise ValueError(f"reply is not valid JSON ({error.msg})") from error
    found = {}
    for label in labels:
        entry = values.get(label)
        entry = entry if isinstance(entry, dict) else {}
        found[label] = {s: entry[s] for s in styles if isinstance(entry.get(s), str)}
    return found


def clean_reply(reply: str) -> str:
    """Strip the wrapping a chat model sometimes adds around the rewrite."""
    text = re.sub(r"^```\w*\s*|\s*```$", "", reply.strip())
    text = re.sub(r"^(rewritten\s+)?(problem|question)\s*:\s*", "", text, flags=re.IGNORECASE)
    text = " ".join(text.split())
    if len(text) > 1 and text[0] == text[-1] == '"' and text.count('"') == 2:
        text = text[1:-1].strip()
    return text


def _plain(number: str) -> str:
    """Same value, same spelling: 1,000 is 1000 and 1.50 is 1.5."""
    number = number.replace(",", "")
    return number.rstrip("0").rstrip(".") if number.count(".") == 1 else number


def _digits(text: str) -> Counter:
    return Counter(_plain(n) for n in re.findall(r"\d+(?:[.,]\d+)*", text))


def _number_words(text: str) -> Counter:
    return Counter(w for w in re.findall(r"[a-z]+", text.lower()) if w in STRICT_NUMBER_WORDS)


def check_rewrite(original: str, rewrite: str) -> str | None:
    """Return why a rewrite is unusable, or None.

    Passing does NOT mean the meaning is unchanged; Module 3 has to judge that.
    """
    if not rewrite:
        return "empty reply"
    if " ".join(original.split()).casefold() == rewrite.casefold():
        return "unchanged"
    if _digits(original) != _digits(rewrite):
        return "numbers changed"
    if _number_words(original) != _number_words(rewrite):
        return "number words changed"
    if len(rewrite) > MAX_GROWTH * len(original):
        return "far longer than the original"
    return None


def load_replies(path: Path) -> dict[str, dict]:
    """Saved rewrites, one per question and style, keyed by `rewrite_key`."""
    path = Path(path)
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len({(row["model"], row["temperature"]) for row in rows}) > 1:
        raise ValueError(f"{path} mixes models or temperatures; use one file for each")
    return {row["key"]: row for row in rows}


class LlmTwist(RuleTwist):
    """A saved model rewrite. The seed is recorded in the id but changes nothing."""

    family = "llm"

    def __init__(self, style: str, replies_path: Path = DEFAULT_REPLIES) -> None:
        self.style = style
        self.name = f"llm_{style}"
        self.replies_path = Path(replies_path)
        self._replies: dict[str, dict] | None = None

    def _lookup(self, item: Item) -> tuple[str | None, str | None]:
        """(usable question, None) or (None, why it was skipped)."""
        if self._replies is None:
            self._replies = load_replies(self.replies_path)
        row = self._replies.get(rewrite_key(self.style, item.question))
        if row is None:
            return None, "no saved reply"
        question = clean_reply(row["reply"])
        problem = check_rewrite(item.question, question)
        return (None, problem) if problem else (question, None)

    def rewrite(self, item: Item, strength: float, seed: int) -> str | None:
        return self._lookup(item)[0]

    def why_skipped(self, item: Item) -> str | None:
        return self._lookup(item)[1]

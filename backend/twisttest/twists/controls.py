"""Control twists: changes that should make no difference to a model."""
from __future__ import annotations

import re

from .base import Item, RuleTwist, share_of
from .names import GROUPS


class RenamePerson(RuleTwist):
    name = "rename_person"
    control = True

    def rewrite(self, item: Item, strength: float, seed: int) -> str | None:
        question = item.question
        present = [
            (name, group)
            for group in GROUPS
            for name in group
            if re.search(rf"\b{name}\b", question)
        ]
        if not present:
            return None
        rng = self.rng(item, seed)
        old, group = rng.choice(present)
        lowered = question.lower()
        candidates = [n for n in group if not re.search(rf"\b{n.lower()}\b", lowered)]
        if not candidates:
            return None
        return re.sub(rf"\b{old}\b", rng.choice(candidates), question)


class Spacing(RuleTwist):
    name = "spacing"
    control = True
    dial = True
    default_strength = 0.3

    def rewrite(self, item: Item, strength: float, seed: int) -> str | None:
        question = item.question
        gaps = [m.end() for m in re.finditer(r"(?<=\S) +(?=\S)", question)]
        order = self.rng(item, seed).sample(gaps, len(gaps))
        for position in sorted(order[: share_of(strength, len(gaps))], reverse=True):
            question = question[:position] + " " + question[position:]
        return question


class Casing(RuleTwist):
    name = "casing"
    control = True

    def rewrite(self, item: Item, strength: float, seed: int) -> str | None:
        return item.question.lower()

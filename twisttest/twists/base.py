"""Shared types for twists, as fixed by the shared contract."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Protocol


@dataclass
class Item:
    item_id: str
    benchmark: str
    question: str
    answer: str


@dataclass
class Variant:
    variant_id: str
    item_id: str
    twist: str
    family: str
    strength: float
    seed: int
    control: bool
    question: str
    answer: str
    answer_changed: bool


class Twist(Protocol):
    name: str
    family: str  # "safe" | "recomputed" | "llm"
    control: bool

    def apply(self, item: Item, strength: float, seed: int) -> Variant | None:
        """Return the twisted variant, or None if this item cannot be twisted."""
        ...


class RuleTwist:
    """Common plumbing for rule-based twists. Subclasses implement `rewrite`.

    `dial` says whether strength changes the output. Twists without a dial only
    accept strength 1.0, so a report can never show a fake dose-response.
    """

    name: str
    family = "safe"
    control = False
    dial = False
    default_strength = 1.0

    def rewrite(self, item: Item, strength: float, seed: int) -> str | None:
        raise NotImplementedError

    def check_strength(self, strength: float) -> None:
        if not 0.0 < strength <= 1.0:
            raise ValueError(f"{self.name}: strength must be in (0, 1], got {strength}")
        if not self.dial and strength != 1.0:
            raise ValueError(f"{self.name} has no strength dial; use 1.0, got {strength}")

    def apply(self, item: Item, strength: float, seed: int) -> Variant | None:
        strength = float(strength)
        self.check_strength(strength)
        question = self.rewrite(item, strength, seed)
        # An unchanged question is not a twist; counting it would dilute the gap.
        if question is None or question == item.question:
            return None
        return Variant(
            variant_id=f"{item.item_id}__{self.name}__{strength}__{seed}",
            item_id=item.item_id,
            twist=self.name,
            family=self.family,
            strength=strength,
            seed=seed,
            control=self.control,
            question=question,
            answer=item.answer,
            answer_changed=False,
        )

    def rng(self, item: Item, seed: int) -> random.Random:
        """Per-item generator: output does not depend on which other items ran.

        Strength is deliberately left out, so a stronger setting changes a
        superset of the places a weaker one does.
        """
        return random.Random(f"{seed}|{item.item_id}|{self.name}")


def share_of(strength: float, total: int) -> int:
    """How many of `total` places to change: nearest whole number, at least one."""
    if total == 0:
        return 0
    return min(total, max(1, math.floor(strength * total + 0.5)))

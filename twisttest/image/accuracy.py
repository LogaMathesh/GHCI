"""Are the requested objects there, in the right number and on the right side, and is
the requested text spelled correctly? Measured by code; the judge gives a second opinion."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from twisttest.image.items import ImageItem
from twisttest.image.ocr import found_words, nearest, read_views, words


@dataclass
class Demand:
    """One thing the request asked for. status: "pass", "fail", or None if not measured."""
    name: str
    status: str | None
    reason: str = ""


@dataclass
class Accuracy:
    demands: list[Demand] = field(default_factory=list)  # empty: nothing to check


def side_of(centres: list[tuple[float, float]], product_x: float) -> str:
    sides = {"left" if x < product_x else "right" for x, _ in centres}
    return sides.pop() if len(sides) == 1 else "both sides"


def check_accuracy(item: ImageItem, output: np.ndarray, detector,
                   product_centre: tuple[float, float] | None) -> Accuracy:
    result = Accuracy()
    objects = detector.find(output) if item.counts and detector else []
    for name, want in item.counts.items():
        if detector is None or not detector_knows(name):
            result.demands.append(Demand(f"count_{name}", None, "no detector for this object"))
            continue
        centres = [centre for kind, _, centre in objects if kind == name]
        count, side = want["count"], want["side"]
        if len(centres) != count:
            result.demands.append(Demand(f"count_{name}", "fail",
                                         f"{len(centres)} {name}(s) counted, {count} requested"))
        elif side and product_centre is None:
            result.demands.append(Demand(f"count_{name}", None, "the product was not located, so "
                                                                "the side could not be measured"))
        elif side and side_of(centres, product_centre[0]) != side:
            result.demands.append(Demand(
                f"count_{name}", "fail",
                f"{name}(s) on {side_of(centres, product_centre[0])}, {side} requested"))
        else:
            result.demands.append(Demand(f"count_{name}", "pass"))
    if item.add_text:
        expected = words(item.add_text)
        lines = read_views(output, expected)
        missing = [w for w in expected if w not in found_words(lines, expected)]
        if missing:
            read = nearest(missing[0], lines)
            why = f'added text reads "{read.upper()}"' if read else "added text not found"
            result.demands.append(Demand("add_text", "fail", f'{why}, expected "{item.add_text}"'))
        else:
            result.demands.append(Demand("add_text", "pass"))
    return result


def detector_knows(name: str) -> bool:
    from twisttest.image.detector import CLASSES

    return name in CLASSES

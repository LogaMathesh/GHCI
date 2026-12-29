"""Is a harder version still a fair test? If not, the model is never asked."""

from __future__ import annotations

import re

import numpy as np

from twisttest.image.items import ImageItem
from twisttest.image.ocr import found_words, read_views, words
from twisttest.image.twists import QUOTED, Product


def crop(image: np.ndarray, mask: np.ndarray, pad: float = 0.04) -> np.ndarray:
    """The part of the picture around the product."""
    ys, xs = np.nonzero(mask)
    extra = int(pad * max(image.shape[:2]))
    return image[max(0, ys.min() - extra):ys.max() + extra + 1,
                 max(0, xs.min() - extra):xs.max() + extra + 1]


def readable_words(photo: np.ndarray, mask: np.ndarray, label_text: str) -> set[str]:
    """The label words that can be read in a photo. Only these are asked of a model."""
    expected = words(label_text)
    return found_words(read_views(crop(photo, mask), expected), expected) if expected else set()


def check_variant(item: ImageItem, product: Product, row: dict, photo: np.ndarray,
                  clean_words: set[str]) -> tuple[str, str]:
    """("passed" or "rejected", why)."""
    if row["family"] == "request":
        kept = (QUOTED.findall(item.request) == QUOTED.findall(row["request"])
                and re.findall(r"\d+", item.request) == re.findall(r"\d+", row["request"]))
        return ("passed", "") if kept else ("rejected", "a number or quoted text was changed")
    if row["twist"] == "cluttered_photo" and not np.array_equal(
            photo[product.mask], product.photo[product.mask]):
        return "rejected", "something covers the product"
    lost = clean_words - readable_words(photo, product.mask, item.label_text)
    if lost:
        return "rejected", f"label no longer readable: {', '.join(sorted(lost))}"
    return "passed", ""

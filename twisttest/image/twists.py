"""Harder versions of an item: worse photos and sloppier requests.

The right answer never changes: the output is always judged against the clean
photo and the clean request.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

import cv2
import numpy as np

from twisttest.image.items import ImageItem
from twisttest.twists.base import Item, share_of
from twisttest.twists.safe import Typos

MAX_CLUTTER = 5
QUOTED = re.compile(r'"[^"]*"|“[^”]*”|(?<!\w)\'[^\']*\'(?!\w)')


@dataclass(frozen=True)
class Product:
    """A product's photo and outline, ready to use."""
    product_id: str
    photo: np.ndarray
    mask: np.ndarray
    product_class: str | None = None


def rng_for(item: ImageItem, twist: str, seed: int) -> random.Random:
    return random.Random(f"{seed}|{item.item_id}|{twist}")


def blurry_photo(photo: np.ndarray, strength: float) -> np.ndarray:
    """Out of focus. Strength 1 is a blur radius of 1% of the photo's longer side."""
    return cv2.GaussianBlur(photo, (0, 0), 0.01 * strength * max(photo.shape[:2]))


def photo_resave(photo: np.ndarray) -> np.ndarray:
    """Saved once more as a good JPEG. Should change nothing."""
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(photo, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok
    return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def _box(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def cluttered_photo(item: ImageItem, product: Product, others: list[Product], strength: float,
                    seed: int) -> np.ndarray | None:
    """Other products of the pack placed around and behind this one, never over it."""
    usable = [o for o in others
              if o.product_id != product.product_id and o.product_class not in item.counts]
    if not usable:
        return None
    rng = rng_for(item, "cluttered_photo", seed)
    height, width = product.mask.shape
    left, top, right, bottom = _box(product.mask)
    scene = product.photo.copy()
    taken = product.mask.copy()
    placed = 0
    for _ in range(share_of(strength, MAX_CLUTTER)):
        other = rng.choice(usable)
        x0, y0, x1, y1 = _box(other.mask)
        size = rng.uniform(0.45, 0.75) * (bottom - top)
        scale = min(size / (y1 - y0), 0.6 * width / (x1 - x0))
        w, h = max(8, round((x1 - x0) * scale)), max(8, round((y1 - y0) * scale))
        if h >= height or w >= width:
            continue
        cut = cv2.resize(other.photo[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_AREA)
        shape = cv2.resize(other.mask[y0:y1, x0:x1].astype(np.uint8), (w, h),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
        for _attempt in range(40):
            x = rng.randint(0, width - w)
            y = min(height - h, max(0, bottom - h + rng.randint(-h // 4, h // 8)))
            free = shape & ~taken[y:y + h, x:x + w]
            if free.sum() >= 0.6 * shape.sum():  # otherwise it is mostly hidden
                scene[y:y + h, x:x + w][free] = cut[free]
                taken[y:y + h, x:x + w] |= shape
                placed += 1
                break
    return scene if placed else None


def prompt_typos(item: ImageItem, strength: float, seed: int) -> str | None:
    """Swapped letters in the request. Numbers and quoted text are left alone."""
    quoted = QUOTED.findall(item.request)
    # A word with a digit in it is skipped by the typo rule, so it protects the quote.
    text = item.request
    for index, part in enumerate(quoted):
        text = text.replace(part, f"Q{index}Q", 1)
    changed = Typos().rewrite(Item(item.item_id, "image", text, "-"), strength, seed)
    for index, part in enumerate(quoted):
        changed = changed.replace(f"Q{index}Q", part, 1)
    return None if changed == item.request else changed


PHOTO_TWISTS = ("blurry_photo", "cluttered_photo", "photo_resave")
TWISTS = {  # name -> default strength
    "blurry_photo": 0.3, "cluttered_photo": 0.6, "prompt_typos": 0.2, "photo_resave": 1.0,
}
CONTROLS = ("photo_resave",)


def parse_twists(specs: list[str]) -> list[tuple[str, float]]:
    pairs = []
    for spec in specs:
        name, _, value = spec.partition(":")
        if name not in TWISTS:
            raise ValueError(f"unknown harder version {name!r}; choose from {', '.join(TWISTS)}")
        try:
            strength = float(value) if value else TWISTS[name]
        except ValueError:
            raise ValueError(f"{name}: strength must be a number, got {value!r}") from None
        if not 0 < strength <= 1 or name in CONTROLS and strength != 1:
            raise ValueError(f"{name}: strength must be above 0 and at most 1 (exactly 1 for controls)")
        if (name, strength) in pairs:
            raise ValueError(f"{name}:{strength} was requested twice")
        pairs.append((name, strength))
    return pairs


def make_variant(item: ImageItem, products: dict[str, Product], name: str, strength: float,
                 seed: int) -> tuple[dict, np.ndarray] | None:
    """The variant's row and its photo, or None if this item cannot be changed this way."""
    product = products[item.product_id]
    request, photo = item.request, product.photo
    if name == "prompt_typos":
        request = prompt_typos(item, strength, seed)
    elif name == "blurry_photo":
        photo = blurry_photo(photo, strength)
    elif name == "photo_resave":
        photo = photo_resave(photo)
    else:
        photo = cluttered_photo(item, product, list(products.values()), strength, seed)
    if request is None or photo is None:
        return None
    control = name in CONTROLS
    return {
        "variant_id": f"{item.item_id}__{name}__{strength}__{seed}", "item_id": item.item_id,
        "twist": name, "family": "photo" if name in PHOTO_TWISTS else "request",
        "strength": strength, "seed": seed, "control": control, "request": request,
        "answer_changed": False,
    }, photo

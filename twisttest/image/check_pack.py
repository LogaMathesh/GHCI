"""Check a test pack before spending money on it.

    python -m twisttest.image.check_pack --pack data/image/items.jsonl

For each product: is the outline plausible, which label words can be read, and are there
enough details to find it again in an output? Products that cannot be measured by code
still work, but their preservation is then judged by the AI judge alone.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from twisttest.image.fairness import readable_words
from twisttest.image.items import load_mask, load_pack, load_photo
from twisttest.image.ocr import words
from twisttest.image.preserve import check_preservation


def check_product(item) -> tuple[bool, str]:
    """(measurable by code, one line about it)."""
    photo = load_photo(item.photo)
    mask = load_mask(item.mask, photo.shape)
    if not 0.01 < mask.mean() < 0.95:
        return False, f"BAD OUTLINE: it covers {mask.mean():.0%} of the photo"
    expected = set(words(item.label_text))
    seen = readable_words(photo, mask, item.label_text)
    found = check_preservation(photo, mask, photo, set())
    located = found.status is not None
    text = f"outline {mask.mean():.0%}, label words read {len(seen)} of {len(expected)}"
    if expected - seen:
        text += f" (not read: {', '.join(sorted(expected - seen))})"
    text += f", details {found.measures['matches']}"
    if not located:
        text += "; TOO PLAIN to locate, so only the AI judge will check it"
    return located, text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pack", type=Path, default=Path("data/image/items.jsonl"))
    args = parser.parse_args(argv)
    try:
        items = load_pack(args.pack)
        products = {item.product_id: item for item in items}
        good = 0
        for name, item in products.items():
            located, text = check_product(item)
            good += located
            print(f"{name}: {text}")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"\n{len(items)} requests, {len(products)} products, {good} measurable by code")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

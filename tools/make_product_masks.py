"""Draw a first outline (mask) for each product photo, for a person to check.

    python tools/make_product_masks.py --photos data/image/photos --masks data/image/masks

The product must be near the middle, on a plain background, not touching the photo's edge.
An existing mask is never overwritten. Look at every preview: the kept part is shown normally
and the rest is dimmed red. Fix a bad mask in any paint program (white product, black rest).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from twisttest.image.items import load_photo  # noqa: E402

PHOTOS = (".jpg", ".jpeg", ".png", ".webp")


def outline(photo: np.ndarray) -> np.ndarray:
    """A guess at the product: True inside its largest piece, with holes filled."""
    height, width = photo.shape[:2]
    margin = max(4, int(0.03 * min(height, width)))
    marks = np.zeros((height, width), np.uint8)
    box = (margin, margin, width - 2 * margin, height - 2 * margin)
    cv2.setRNGSeed(0)
    cv2.grabCut(cv2.cvtColor(photo, cv2.COLOR_RGB2BGR), marks, box, np.zeros((1, 65)), np.zeros((1, 65)),
                6, cv2.GC_INIT_WITH_RECT)
    kept = np.isin(marks, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    contours, _ = cv2.findContours(kept, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    mask = np.zeros_like(kept)
    if contours:
        cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    return mask.astype(bool)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--photos", type=Path, default=Path("data/image/photos"))
    parser.add_argument("--masks", type=Path, default=Path("data/image/masks"))
    parser.add_argument("--previews", type=Path, default=Path("runs/image/mask-previews"))
    args = parser.parse_args(argv)
    photos = sorted(p for p in args.photos.glob("*") if p.suffix.lower() in PHOTOS)
    if not photos:
        parser.error(f"no photos in {args.photos}")
    for folder in (args.masks, args.previews):
        folder.mkdir(parents=True, exist_ok=True)
    for path in photos:
        target = args.masks / f"{path.stem}.png"
        if target.exists():
            print(f"{path.name}: mask exists, left alone")
            continue
        photo = load_photo(path)
        mask = outline(photo)
        Image.fromarray(mask.astype(np.uint8) * 255).save(target)
        preview = photo.copy()
        preview[~mask] = preview[~mask] // 3 + np.array([110, 0, 0], np.uint8)
        Image.fromarray(preview).save(args.previews / f"{path.stem}.jpg")
        print(f"{path.name}: {mask.mean():.0%} of the photo kept")
    print(f"Check every preview in {args.previews}")


if __name__ == "__main__":
    main()

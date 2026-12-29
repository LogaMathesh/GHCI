"""Draw a first outline (mask) for each product photo, for a person to check.

    python tools/make_product_masks.py --photos data/image/photos --masks data/image/masks

The product must be near the middle, on a plain background, not touching the photo's edge.
An existing mask is never overwritten. Look at every preview: the kept part is shown normally
and the rest is dimmed red. Fix a bad mask in any paint program (white product, black rest).

Where the first guess is wrong, --hints names a JSON file of hand-traced polygons, in pixels
of the photo at its usual size (at most 1024): {"<photo name>": {"shapes": [[[x, y], ...]],
"gaps": [...]}}. The edge is then refined only close to the traced shapes. Gaps are cut out as
traced. With gaps alone, the shape is guessed as usual.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from twisttest.image.items import load_photo  # noqa: E402

NEAR = 6  # how far, in pixels, the true edge may be from a traced one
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


def _filled(polygons: list, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    for polygon in polygons:
        cv2.fillPoly(mask, [np.array(polygon, np.int32)], 1)
    return mask


def hinted_outline(photo: np.ndarray, shapes: list, gaps: list) -> np.ndarray:
    """The outline near the traced shapes, or the usual guess, without the traced gaps."""
    size = photo.shape[:2]
    if shapes:
        traced = _filled(shapes, size)
        around = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * NEAR + 1, 2 * NEAR + 1))
        marks = np.where(traced == 1, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        marks[cv2.erode(traced, around, borderValue=1) == 1] = cv2.GC_FGD
        marks[cv2.dilate(traced, around) == 0] = cv2.GC_BGD
        marks[_filled(gaps, size) == 1] = cv2.GC_BGD
        cv2.setRNGSeed(0)
        cv2.grabCut(cv2.cvtColor(photo, cv2.COLOR_RGB2BGR), marks, None, np.zeros((1, 65)), np.zeros((1, 65)),
                    3, cv2.GC_INIT_WITH_MASK)
        mask = np.isin(marks, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
        mask = cv2.medianBlur(mask, 5)  # no ragged edge
    else:
        mask = outline(photo).astype(np.uint8)
    return (mask == 1) & (_filled(gaps, size) == 0)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--photos", type=Path, default=Path("data/image/photos"))
    parser.add_argument("--masks", type=Path, default=Path("data/image/masks"))
    parser.add_argument("--previews", type=Path, default=Path("runs/image/mask-previews"))
    parser.add_argument("--hints", type=Path, help="JSON file of hand-traced polygons")
    args = parser.parse_args(argv)
    hints = json.loads(args.hints.read_text(encoding="utf-8")) if args.hints else {}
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
        hint = hints.get(path.stem)
        mask = hinted_outline(photo, hint.get("shapes", []), hint.get("gaps", [])) if hint else outline(photo)
        Image.fromarray(mask.astype(np.uint8) * 255).save(target)
        preview = photo.copy()
        preview[~mask] = preview[~mask] // 3 + np.array([110, 0, 0], np.uint8)
        Image.fromarray(preview).save(args.previews / f"{path.stem}.jpg")
        print(f"{path.name}: {mask.mean():.0%} of the photo kept")
    print(f"Check every preview in {args.previews}")


if __name__ == "__main__":
    main()

"""Did the product survive the edit? Measured by code, without asking an AI.

The product of the clean photo is found in the output by matching small details,
and the output is lined up with the clean photo. Then the shape, colour,
structure and label are compared inside the product's outline only, so a new
background, a move, a resize or a small turn does not count as damage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from twisttest.image.fairness import crop
from twisttest.image.ocr import found_words, nearest, read_views

# Limits. Tune them on pilot images only, never on the images people rate.
MIN_MATCHES = 14  # fewer matching details than this: the product was not located
MAX_STRETCH = 1.15  # one direction scaled this much more than the other
MIN_VISIBLE = 0.90  # share of the product inside the picture
MAX_TINT = 20.0  # colour change of the whole product, Lab units (new light gives a few)
MAX_PATCH = 26.0  # colour change of a part of it, on top of the whole product's change
MIN_STRUCTURE = 0.55  # similarity of the light-dark pattern, 1 is identical
LIMITS = {"min_matches": MIN_MATCHES, "max_stretch": MAX_STRETCH, "min_visible": MIN_VISIBLE,
          "max_tint": MAX_TINT, "max_patch": MAX_PATCH, "min_structure": MIN_STRUCTURE}


@dataclass
class Preservation:
    status: str | None  # "pass", "fail", or None when code could not measure it
    reasons: list[str] = field(default_factory=list)
    measures: dict = field(default_factory=dict)
    centre: tuple[float, float] | None = None  # where the product is in the output


def _grey(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def _features(image: np.ndarray, mask: np.ndarray | None):
    area = None if mask is None else mask.astype(np.uint8) * 255
    points, details = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.02).detectAndCompute(
        _grey(image), area)
    return points, details


def _sane(h: np.ndarray | None, mask: np.ndarray) -> bool:
    """Whether a mapping is one a real product could have undergone."""
    if h is None or not np.isfinite(h).all():
        return False
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    corners = np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]])
    moved = cv2.perspectiveTransform(corners, h)[0]
    if not cv2.isContourConvex(moved.astype(np.float32)):
        return False
    scale = cv2.contourArea(moved.astype(np.float32)) / max(1.0, (x1 - x0) * (y1 - y0))
    return 0.01 < scale < 100


def _locate(points, details, points_out, details_out, mask) -> tuple[np.ndarray | None, np.ndarray]:
    """(mapping clean -> output, indices of the output details it explains)."""
    none = np.array([], dtype=int)
    if details is None or details_out is None or len(points) < MIN_MATCHES or len(points_out) < 2:
        return None, none
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(details, details_out, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < MIN_MATCHES:
        return None, none
    source = np.float32([points[m.queryIdx].pt for m in good])
    target = np.float32([points_out[m.trainIdx].pt for m in good])
    h, inside = cv2.findHomography(source, target, cv2.USAC_MAGSAC, 4.0, maxIters=5000)
    if inside is None or not _sane(h, mask):
        return None, none
    used = np.array([m.trainIdx for m, keep in zip(good, inside.ravel()) if keep])
    return (h, used) if len(used) >= MIN_MATCHES else (None, none)


def _stretch(h: np.ndarray, centre: np.ndarray) -> float:
    """How much more one direction was scaled than the other, at the product's centre."""
    around = np.float32([[centre, centre + [1, 0], centre + [0, 1]]])
    p, px, py = cv2.perspectiveTransform(around, h)[0]
    big, small = np.linalg.svd(np.column_stack([px - p, py - p]), compute_uv=False)
    return float(big / max(small, 1e-6))


def _in_picture(outline: np.ndarray, shape: tuple[int, ...]) -> bool:
    """Whether at least half of a found product's outline is inside the picture. A few matching
    letters in some added text can also look like a find, but a bent one that is mostly outside."""
    height, width = shape[:2]
    frame = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    inside, _ = cv2.intersectConvexConvex(outline.astype(np.float32), frame)
    return inside >= 0.5 * cv2.contourArea(outline.astype(np.float32))


def _structure(a: np.ndarray, b: np.ndarray, size: float) -> np.ndarray:
    """Local similarity (SSIM) of two light-dark pictures, ignoring fine blur."""
    soft, window = 0.008 * size, max(1.5, 0.02 * size)
    a, b = (cv2.GaussianBlur(x.astype(np.float32), (0, 0), soft) for x in (a, b))

    def mean(x):
        return cv2.GaussianBlur(x, (0, 0), window)

    ma, mb = mean(a), mean(b)
    va, vb, vab = mean(a * a) - ma**2, mean(b * b) - mb**2, mean(a * b) - ma * mb
    # The brightness term is left out: a darker room is not damage.
    return (2 * vab + 58.5) / (va + vb + 58.5)


def check_preservation(clean: np.ndarray, mask: np.ndarray, output: np.ndarray,
                       label_words: set[str]) -> Preservation:
    """label_words: the label words that could be read in the clean photo."""
    points, details = _features(clean, mask)
    points_out, details_out = _features(output, None)
    h, used = _locate(points, details, points_out, details_out, mask)
    if h is None:
        return Preservation(None, ["the product could not be located by matching details"],
                            {"matches": int(len(used))})

    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    size = float(max(xs.max() - xs.min(), ys.max() - ys.min()))
    centre = np.float32([xs.mean(), ys.mean()])
    centre_out = cv2.perspectiveTransform(centre.reshape(1, 1, 2), h)[0, 0]
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    lined_up = cv2.warpPerspective(output, h, (width, height), flags=flags)
    inside = cv2.warpPerspective(np.ones(output.shape[:2], np.uint8), h, (width, height),
                                 flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP).astype(bool)
    visible = float((inside & mask).sum() / mask.sum())
    edge = max(3, int(0.02 * size)) | 1
    core = cv2.erode((mask & inside).astype(np.uint8), np.ones((edge, edge), np.uint8)).astype(bool)
    if core.sum() < 100:
        return Preservation("fail", ["most of the product is outside the picture"],
                            {"matches": int(len(used)), "visible": visible})

    reasons = []
    stretch = _stretch(h, centre)
    if stretch > MAX_STRETCH:
        reasons.append(f"shape changed: stretched {round((stretch - 1) * 100)}% in one direction")
    if visible < MIN_VISIBLE:
        reasons.append(f"product cut off: only {visible:.0%} is inside the picture")

    lab_a, lab_b = (cv2.cvtColor(x.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
                    for x in (clean, lined_up))
    change = cv2.GaussianBlur(lab_b[..., 1:] - lab_a[..., 1:], (0, 0), max(1.0, 0.015 * size))[core]
    typical = np.median(change, axis=0)
    tint = float(np.linalg.norm(typical))
    patch = float(np.percentile(np.linalg.norm(change - typical, axis=1), 95))
    if tint > MAX_TINT:
        reasons.append(f"product colour changed (difference {tint:.0f}, limit {MAX_TINT:.0f})")
    elif patch > MAX_PATCH:
        reasons.append(f"part of the product changed colour (difference {patch:.0f}, "
                       f"limit {MAX_PATCH:.0f})")

    structure = float(_structure(lab_a[..., 0] * 2.55, lab_b[..., 0] * 2.55, size)[core].mean())
    if structure < MIN_STRUCTURE:
        reasons.append(f"product details changed (similarity {structure:.2f}, "
                       f"limit {MIN_STRUCTURE:.2f})")

    # A second product shows up as another full set of the same details.
    rest = np.setdiff1d(np.arange(len(points_out)), used)
    box = np.float32([[[xs.min(), ys.min()], [xs.max(), ys.min()],
                       [xs.max(), ys.max()], [xs.min(), ys.max()]]])
    found = cv2.perspectiveTransform(box, h)[0]
    rest = np.array([i for i in rest
                     if cv2.pointPolygonTest(found, points_out[i].pt, False) < 0], dtype=int)
    if len(rest) >= MIN_MATCHES:
        again, twice = _locate(points, details, [points_out[i] for i in rest], details_out[rest], mask)
        if (again is not None and len(twice) >= max(MIN_MATCHES, 0.4 * len(used))
                and _in_picture(cv2.perspectiveTransform(box, again)[0], output.shape)):
            reasons.append("the product appears more than once")

    missing = []
    if label_words:
        lines = read_views(crop(lined_up, mask), sorted(label_words))
        missing = sorted(label_words - found_words(lines, sorted(label_words)))
        if missing:  # small products are read better at their own size
            x, y, w, box_h = cv2.boundingRect(found.astype(np.int32))
            own = output[max(0, y):max(0, y + box_h), max(0, x):max(0, x + w)]
            if min(own.shape[:2]) >= 16:
                lines = lines + read_views(own, missing)
            missing = sorted(label_words - found_words(lines, sorted(label_words)))
        for word in missing:
            read = nearest(word, lines)
            reasons.append(f'label reads "{read.upper()}", expected "{word.upper()}"' if read
                           else f'label word "{word.upper()}" is missing or unreadable')

    return Preservation(
        "fail" if reasons else "pass", reasons,
        {"matches": int(len(used)), "stretch": round(stretch, 3), "visible": round(visible, 3),
         "tint": round(tint, 1), "patch": round(patch, 1), "structure": round(structure, 3),
         "label_words": len(label_words), "label_words_missing": len(missing)},
        (float(centre_out[0]), float(centre_out[1])),
    )

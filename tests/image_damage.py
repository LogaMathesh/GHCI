"""Known damage and known harmless changes, to test the checks against."""

from __future__ import annotations

import cv2
import numpy as np

SCENE = (176, 128, 84)


def place(photo: np.ndarray, mask: np.ndarray, scale_x=0.8, scale_y=0.8, angle=0.0, shift=(0, 0),
          copies=1) -> np.ndarray:
    """The product moved onto a new, textured background."""
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    cx, cy = float(xs.mean()), float(ys.mean())
    rng = np.random.default_rng(3)
    scene = np.clip(np.array(SCENE) + cv2.GaussianBlur(
        rng.normal(0, 60, (height, width, 1)).astype(np.float32), (0, 0), 3)[..., None] * 4, 0, 255).astype(np.uint8)
    a = np.deg2rad(angle)
    linear = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.diag([scale_x, scale_y])
    for n in range(copies):
        offset = np.array(shift) + ([0, 0] if copies == 1 else [(-1) ** n * width * 0.24, 0])
        move = np.column_stack([linear, np.array([cx, cy]) - linear @ [cx, cy] + offset]).astype(np.float32)
        body = cv2.warpAffine(photo, move, (width, height), flags=cv2.INTER_AREA)
        alpha = cv2.warpAffine(mask.astype(np.float32), move, (width, height))[..., None]
        scene = (body * alpha + scene * (1 - alpha)).astype(np.uint8)
    return scene


def recolour(photo, mask):
    out = photo.copy()
    out[mask] = out[mask][:, [2, 0, 1]]
    return out


def recolour_top(photo, mask):
    ys, _ = np.nonzero(mask)
    top = mask.copy()
    top[int(ys.min() + 0.25 * (ys.max() - ys.min())):] = False
    out = photo.copy()
    out[top] = (220, 40, 40)
    return out


def smear_label(photo, mask):
    ys, xs = np.nonzero(mask)
    cy, cx = int((ys.min() + ys.max()) / 2) + 20, int((xs.min() + xs.max()) / 2)
    out = photo.copy()
    box = np.s_[cy - 40:cy + 110, cx - 100:cx + 100]
    out[box] = cv2.GaussianBlur(out[box], (0, 0), 9)
    return out


def warm_light(image):
    return np.clip(image * np.array([1.0, 0.93, 0.80]), 0, 255).astype(np.uint8)


def dim_light(image):
    return (image * 0.7).astype(np.uint8)

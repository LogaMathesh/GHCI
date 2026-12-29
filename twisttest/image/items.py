"""The test pack: product photos, outlines, requests, and what each request demands.

One JSON object per line. Paths are relative to the pack file:

    {"item_id": "shampoo-table", "product_id": "shampoo", "photo": "photos/shampoo.jpg",
     "mask": "masks/shampoo.png", "product": "green shampoo bottle",
     "label_text": "FRESH SHAMPOO 500ML",
     "request": "Place this on a wooden table and keep the label unchanged.",
     "asks": ["Is the product standing on a wooden table?"],
     "counts": {"orange": {"count": 2, "side": "left"}}, "add_text": null,
     "product_class": "bottle"}

"asks" are yes/no questions where yes means the request was followed. "counts",
"add_text" and "product_class" are optional. A mask is white on the product.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from twisttest.analysis.io import read_jsonl

MAX_SIDE = 1024  # photos are shrunk to this before anything else
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
SIDES = (None, "left", "right")


@dataclass(frozen=True)
class ImageItem:
    item_id: str
    product_id: str
    photo: Path
    mask: Path
    product: str
    label_text: str
    request: str
    asks: tuple[str, ...]
    counts: dict[str, dict] = field(default_factory=dict)
    add_text: str | None = None
    product_class: str | None = None

    def as_row(self) -> dict:
        """The item as the run folder stores it (file names only, no local paths)."""
        return {
            "item_id": self.item_id, "product_id": self.product_id, "photo": self.photo.name,
            "mask": self.mask.name, "product": self.product, "label_text": self.label_text,
            "request": self.request, "asks": list(self.asks), "counts": self.counts,
            "add_text": self.add_text, "product_class": self.product_class,
        }


def _shrunk(size: tuple[int, int], max_side: int) -> tuple[int, int]:
    scale = min(1.0, max_side / max(size))
    return max(1, round(size[0] * scale)), max(1, round(size[1] * scale))


def load_photo(path: Path, max_side: int = MAX_SIDE) -> np.ndarray:
    """An RGB array, turned upright and at most max_side on its longer side."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        return np.asarray(image.resize(_shrunk(image.size, max_side), Image.Resampling.LANCZOS)
                          if max(image.size) > max_side else image).copy()


def load_mask(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    """A boolean array of the photo's size: True on the product."""
    height, width = shape[:2]
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("L")
        if abs(image.width / image.height - width / height) > 0.02:
            raise ValueError(f"{path}: the mask's shape does not match its photo")
        return np.asarray(image.resize((width, height), Image.Resampling.NEAREST)) > 127


def png_bytes(image: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def from_bytes(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB")).copy()


def _item(row: dict, folder: Path) -> ImageItem:
    for name in ("item_id", "product_id", "photo", "mask", "product", "request"):
        if not isinstance(row.get(name), str) or not row[name].strip():
            raise ValueError(f"field {name!r} must be a non-empty string")
    for name in ("item_id", "product_id"):
        if not SAFE_ID.fullmatch(row[name]):
            raise ValueError(f"field {name!r} may use only letters, digits, '.', '_' and '-'")
    if not isinstance(row.get("label_text", ""), str):
        raise ValueError("field 'label_text' must be a string (empty if there is no label)")
    asks = row.get("asks")
    if not isinstance(asks, list) or not asks or not all(isinstance(a, str) and a.strip() for a in asks):
        raise ValueError("field 'asks' must be a non-empty list of yes/no questions")

    counts = row.get("counts") or {}
    if not isinstance(counts, dict):
        raise ValueError("field 'counts' must be an object")
    clean_counts = {}
    for name, want in counts.items():
        if not isinstance(want, dict) or type(want.get("count")) is not int or want["count"] < 1:
            raise ValueError(f"counts.{name}: 'count' must be a whole number of at least 1")
        if want.get("side") not in SIDES:
            raise ValueError(f"counts.{name}: 'side' must be \"left\", \"right\" or null")
        clean_counts[name] = {"count": want["count"], "side": want.get("side")}
    if row.get("product_class") in clean_counts:
        raise ValueError("the request adds the same kind of object as the product, "
                         "so the added ones cannot be counted")
    add_text = row.get("add_text")
    if add_text is not None and (not isinstance(add_text, str) or not add_text.strip()):
        raise ValueError("field 'add_text' must be a non-empty string or null")

    paths = {}
    for name in ("photo", "mask"):
        paths[name] = folder / row[name]
        if not paths[name].is_file():
            raise ValueError(f"{name} not found: {paths[name]}")
    return ImageItem(
        item_id=row["item_id"], product_id=row["product_id"], product=row["product"].strip(),
        label_text=row.get("label_text", "").strip(), request=row["request"].strip(),
        asks=tuple(asks), counts=clean_counts, add_text=add_text,
        product_class=row.get("product_class"), **paths,
    )


def load_pack(path: str | Path, max_products: int | None = None) -> list[ImageItem]:
    """The items of a pack file, or of its first max_products products."""
    path = Path(path)
    items: list[ImageItem] = []
    files: dict[str, tuple[Path, Path]] = {}
    for number, row in enumerate(read_jsonl(path), start=1):
        try:
            item = _item(row, path.parent)
            if any(item.item_id == other.item_id for other in items):
                raise ValueError(f"duplicate item_id {item.item_id!r}")
            if files.setdefault(item.product_id, (item.photo, item.mask)) != (item.photo, item.mask):
                raise ValueError(f"product {item.product_id!r} has different photos or masks")
        except ValueError as error:
            raise ValueError(f"{path}, item {number}: {error}") from error
        items.append(item)
    if not items:
        raise ValueError(f"{path}: the pack is empty")
    if max_products is not None:
        keep = list(files)[:max_products]
        items = [item for item in items if item.product_id in keep]
    return items


def pack_hash(items: list[ImageItem]) -> str:
    """One hash over the requests, photos and masks, to tell whether two runs used the same test."""
    digest = hashlib.sha256()
    for item in items:
        digest.update(json.dumps(item.as_row(), sort_keys=True, ensure_ascii=False).encode("utf-8"))
        digest.update(item.photo.read_bytes())
        digest.update(item.mask.read_bytes())
    return digest.hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write all rows, or leave the old file as it was."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)

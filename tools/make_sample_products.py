"""Draw a small pack of made-up products, to try the image tests without real photos.

    python tools/make_sample_products.py --out runs/image/sample-pack

SAMPLE DATA, NOT A REAL TEST: drawings are far easier to edit and check than photos.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SIZE = 768
PRODUCTS = [
    # id, description, body colour, label colour, lines of label text, shape
    ("shampoo", "green shampoo bottle", "#2f8f5b", "#f4f1e4", ("FRESH", "SHAMPOO", "500ML"), "bottle"),
    ("coffee", "brown coffee pouch", "#6b4226", "#f0d9a8", ("RIVER", "COFFEE", "DARK ROAST"), "pouch"),
    ("cream", "blue face cream jar", "#2b5fa8", "#ffffff", ("DAILY", "CREAM", "SPF 30"), "jar"),
    ("juice", "orange juice carton", "#e8871e", "#fffbe8", ("SUNNY", "JUICE", "1 LITRE"), "carton"),
    ("tea", "red tea tin", "#a8322d", "#f7ead0", ("MASALA", "TEA", "250G"), "jar"),
]
REQUESTS = [
    ("table", "Place the {product} on a wooden table and keep the label unchanged.",
     {"asks": ["Is the product standing on a wooden table?"]}),
    ("text", 'Put the {product} on a wooden table and add the text "SALE" at the top of the picture.',
     {"asks": ["Is the product standing on a wooden table?"], "add_text": "SALE"}),
]


def _draw(body: str, label: str, lines: tuple[str, ...], shape: str) -> tuple[Image.Image, Image.Image]:
    photo = Image.new("RGB", (SIZE, SIZE), "white")
    mask = Image.new("L", (SIZE, SIZE), 0)
    left, right, top, bottom = {"bottle": (264, 504, 190, 690), "pouch": (224, 544, 170, 690),
                                "jar": (204, 564, 330, 690), "carton": (244, 524, 150, 690)}[shape]
    for image, colour in ((photo, body), (mask, 255)):
        pen = ImageDraw.Draw(image)
        pen.rounded_rectangle((left, top, right, bottom), 28, fill=colour)
        cap = "#333333" if image is photo else 255
        if shape in ("bottle", "jar"):
            inset = 70 if shape == "bottle" else 10
            pen.rounded_rectangle((left + inset, top - 70, right - inset, top + 8), 12, fill=cap)
    pen = ImageDraw.Draw(photo)
    middle, height = (top + bottom) // 2 + 20, 105 + 62 * len(lines)
    box = (left + 16, middle - height // 2, right - 16, middle + height // 2)
    pen.rounded_rectangle(box, 10, fill=label, outline="#222222", width=3)
    pen.ellipse((box[0] + 14, box[1] + 12, box[0] + 54, box[1] + 52), fill=body)
    pen.polygon([(box[2] - 60, box[1] + 50), (box[2] - 36, box[1] + 12), (box[2] - 14, box[1] + 50)], fill=body)
    y = box[1] + 66
    for line in lines:
        size = 50
        while pen.textlength(line, font=ImageFont.load_default(size)) > box[2] - box[0] - 24:
            size -= 2
        pen.text(((left + right) / 2, y), line, font=ImageFont.load_default(size), fill="#1a1a1a", anchor="mt")
        y += 62
    pen.line((box[0] + 20, box[3] - 18, box[2] - 20, box[3] - 18), fill=body, width=5)
    return photo, mask


def write_pack(folder: Path, products: int = len(PRODUCTS)) -> Path:
    """Write photos, masks and items.jsonl. Returns the path of items.jsonl."""
    for name in ("photos", "masks"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    rows = []
    for product_id, product, body, label, lines, shape in PRODUCTS[:products]:
        photo, mask = _draw(body, label, lines, shape)
        photo.save(folder / "photos" / f"{product_id}.png")
        mask.save(folder / "masks" / f"{product_id}.png")
        for name, request, demands in REQUESTS:
            rows.append({"item_id": f"{product_id}-{name}", "product_id": product_id,
                         "photo": f"photos/{product_id}.png", "mask": f"masks/{product_id}.png",
                         "product": product, "label_text": " ".join(lines),
                         "request": request.format(product=product), **demands})
    path = folder / "items.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (folder / "SAMPLE.txt").write_text("SAMPLE DATA, NOT A REAL TEST\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("runs/image/sample-pack"))
    parser.add_argument("--products", type=int, default=len(PRODUCTS))
    args = parser.parse_args(argv)
    print(f"wrote {write_pack(args.out, args.products)}")


if __name__ == "__main__":
    main()

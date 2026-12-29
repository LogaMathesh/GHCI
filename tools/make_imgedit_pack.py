"""Make a small test pack from ImgEdit's benchmark photos and requests.

    python tools/make_imgedit_pack.py fetch      download and unpack Benchmark.tar (50 MB) only
    python tools/make_imgedit_pack.py inspect    show the JSON files, their fields and edit types
    python tools/make_imgedit_pack.py candidates list 15 background edits and draw them on one sheet
    python tools/make_imgedit_pack.py write      write the pack: 6 photos and data/image/imgedit/items.jsonl
    python tools/make_product_masks.py --photos data/image/imgedit/photos --masks data/image/imgedit/masks \\
        --previews runs/image/mask-previews/imgedit --hints tools/imgedit_outlines.json
    python tools/make_imgedit_pack.py outlines   draw every outline on one sheet and measure each photo

Source: https://huggingface.co/datasets/sysuyy/ImgEdit (Apache-2.0).
Everything stays under data/image/, which git ignores. No image model is called.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = "sysuyy/ImgEdit"
REVISION = "f8de753484a2b6bd37f135fd20d308b66b09a523"  # pinned, so everyone gets the same photos
ARCHIVE = "Benchmark.tar"
RAW = Path("data/image/imgedit-raw")
SHEET = Path("data/image/imgedit-candidates.jpg")
# Keys in singleturn.json, chosen by looking at all 60 object, animal and vehicle photos of
# type "background": one clear main object, mostly inside the frame, and a clear request.
CANDIDATES = ("286", "290", "296", "302", "291", "297", "289", "251", "257", "250", "248", "244", "256", "238", "227")
PACK = Path("data/image/imgedit")
OUTLINES = Path("data/image/imgedit-outlines.jpg")
# Key, product_id, product, and a yes/no question about the new background only.
# The motorcycle is a spare, so it stays last: a run with 5 photos uses the first five.
PICKS = (
    ("290", "baby-onesie", "white baby onesie", "Is the background a grassy field?"),
    ("296", "rain-boot", "flowered rain boot", "Is the background a bright, sunny beach?"),
    ("248", "tiny-house", "blue tiny house", "Is the background a beach?"),
    ("256", "sports-car", "grey sports car", "Is the background a city with skyscrapers and busy streets?"),
    ("238", "blue-bird", "blue bird", "Is the background a beach by the sea?"),
    ("251", "motorcycle", "red motorcycle", "Is the background a snowy mountain landscape?"),
)
MAX_FILES = 20_000
MAX_BYTES = 500 * 1024 * 1024


def extract(archive: Path, target: Path) -> int:
    """Unpack plain files and folders only, never outside target. Returns the number of files."""
    if target.exists() and any(target.iterdir()):
        raise SystemExit(f"{target} is not empty; nothing was unpacked")
    with tarfile.open(archive, "r:") as tar:
        members = tar.getmembers()
        files = [member for member in members if member.isfile()]
        odd = [member.name for member in members if not (member.isfile() or member.isdir())]
        if odd:
            raise SystemExit(f"links or special files in the archive: {odd[:3]}")
        if len(files) > MAX_FILES or sum(member.size for member in files) > MAX_BYTES:
            raise SystemExit("the archive is larger than expected")
        target.mkdir(parents=True, exist_ok=True)
        tar.extractall(target, members=members, filter="data")  # refuses paths outside target
    return len(files)


def fetch(raw: Path) -> None:
    from huggingface_hub import hf_hub_download

    archive = hf_hub_download(REPO, ARCHIVE, repo_type="dataset", revision=REVISION)
    print(f"unpacked {extract(Path(archive), raw)} files into {raw}")


def read(path: Path) -> list | dict:
    """A JSON document, or one object per line: some .json files here hold lines."""
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def inspect(raw: Path) -> None:
    files = [path for path in raw.rglob("*") if path.is_file()]
    print("Files:", dict(Counter((path.parent.relative_to(raw).as_posix(), path.suffix) for path in files)))
    for path in sorted(p for p in files if p.suffix in (".json", ".jsonl")):
        data = read(path)
        rows = list(data.values()) if isinstance(data, dict) else data
        print(f"\n{path.relative_to(raw).as_posix()}: {type(data).__name__} of {len(rows)}")
        print("  first:", json.dumps(next(iter(data.items())) if isinstance(data, dict) else rows[0],
                                     ensure_ascii=False)[:600])
        rows = [row for row in rows if isinstance(row, dict)]
        print("  fields:", dict(Counter(name for row in rows for name in row)))
        for name in ("edit_type", "type", "task"):
            if any(name in row for row in rows):
                print(f"  {name}:", dict(Counter(str(row.get(name)) for row in rows)))


def candidates(raw: Path) -> None:
    from PIL import Image, ImageDraw, ImageOps

    folder = raw / "Benchmark" / "singleturn"
    rows = read(folder / "singleturn.json")
    sheet = Image.new("RGB", (5 * 400, 3 * 430), "white")
    for index, key in enumerate(CANDIDATES):
        row = rows[key]
        if row["edit_type"] != "background":
            raise SystemExit(f"{key} is not a background edit")
        print(f"{index + 1:2}. [{key}] {row['id']} ({row['edit_type']})\n    {row['prompt']}")
        with Image.open(folder / row["id"]) as photo:
            small = ImageOps.contain(photo.convert("RGB"), (390, 390))
        left, top = index % 5 * 400, index // 5 * 430
        sheet.paste(small, (left + 5, top + 35))
        ImageDraw.Draw(sheet).text((left + 8, top + 5), f"{index + 1}  [{key}]", fill="black", font_size=24)
    sheet.save(SHEET)
    print(f"\nPictures: {SHEET}")


def write(raw: Path, pack: Path = PACK, picks: tuple = PICKS) -> Path:
    """Copy the picked photos and write items.jsonl. The outlines are drawn separately."""
    folder = raw / "Benchmark" / "singleturn"
    rows = read(folder / "singleturn.json")
    lines = []
    for key, product_id, product, question in picks:
        row = rows.get(key)
        if row is None or row["edit_type"] != "background":
            raise SystemExit(f"{key} is not a background edit in {folder / 'singleturn.json'}")
        photo = (folder / row["id"]).resolve()
        if not photo.is_relative_to(folder.resolve()) or not photo.is_file():
            raise SystemExit(f"{key}: photo not found: {row['id']}")
        lines.append((photo, {
            "item_id": f"{product_id}-background", "product_id": product_id,
            "photo": f"photos/{product_id}{photo.suffix}", "mask": f"masks/{product_id}.png",
            "product": product, "label_text": "", "request": row["prompt"], "asks": [question],
        }))
    # Nothing is written until every pick has been found.
    (pack / "photos").mkdir(parents=True, exist_ok=True)
    for photo, item in lines:
        shutil.copyfile(photo, pack / item["photo"])
    path = pack / "items.jsonl"
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for _, item in lines),
                    encoding="utf-8", newline="\n")
    print(f"wrote {path}: {len(lines)} requests")
    return path


def outlines(raw: Path, pack: Path = PACK, sheet_path: Path = OUTLINES) -> None:
    """One numbered sheet of the outlines. Each photo is also compared with itself: anything
    but "pass" means code cannot measure whether this product survives an edit."""
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    from twisttest.image.items import load_mask, load_pack, load_photo
    from twisttest.image.preserve import check_preservation

    side = 800
    items = load_pack(pack / "items.jsonl")
    sheet = Image.new("RGB", (3 * (side + 10), -(-len(items) // 3) * (side + 50)), "white")
    for index, item in enumerate(items):
        photo = load_photo(item.photo)
        mask = load_mask(item.mask, photo.shape)
        found = check_preservation(photo, mask, photo, set())
        flag = "" if found.status == "pass" else "  <-- CANNOT BE MEASURED BY CODE"
        print(f"{index + 1}. {item.product_id}: {found.status}, {found.measures['matches']} matches{flag}")
        dimmed = np.where(mask[..., None], photo, photo // 2 + np.array([90, 0, 0], np.uint8)).astype(np.uint8)
        edges, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(dimmed, edges, -1, (0, 255, 255), 2)
        small = Image.fromarray(dimmed)
        small.thumbnail((side, side))
        left, top = index % 3 * (side + 10), index // 3 * (side + 50)
        sheet.paste(small, (left + 5, top + 45))
        ImageDraw.Draw(sheet).text((left + 8, top + 5), f"{index + 1}  {item.product}", fill="black", font_size=30)
    sheet.save(sheet_path, quality=92)
    print(f"Outlines: {sheet_path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("command", choices=("fetch", "inspect", "candidates", "write", "outlines"))
    args = parser.parse_args(argv)
    {"fetch": fetch, "inspect": inspect, "candidates": candidates, "write": write,
     "outlines": outlines}[args.command](args.raw)


if __name__ == "__main__":
    main()

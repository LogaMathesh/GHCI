"""Expanded reproducible reliability evaluation for twisttest/image/.

Completely separate from the preserved 24-case baseline in eval/image_reliability/.
Covers:
  - Part A: Severe cutoff cases (>=15-20% outside frame) + preserved mild cutoff case.
  - Part B: 8 diverse synthetic product shapes/labels, varied backgrounds,
    lighting, rotation angles, blur levels, JPEG qualities, and failure types.
  - Part C: Honest status report on real product photographs (unavailable offline).
  - Part D: Component-wise metrics (preservation, OCR, add_text, verdict aggregation).
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from twisttest.image.accuracy import Accuracy, check_accuracy  # noqa: E402
from twisttest.image.items import ImageItem  # noqa: E402
from twisttest.image.ocr import found_words, read_lines, use_cache, words  # noqa: E402
from twisttest.image.preserve import check_preservation  # noqa: E402
from twisttest.image.verdict import judge_output, usable  # noqa: E402

EVAL_DIR = Path("eval/image_reliability_expanded")
DATASET_DIR = EVAL_DIR / "dataset"
OUT_JSON = EVAL_DIR / "expanded_results.json"

SIZE = 768

BACKGROUNDS = {
    "wood": (176, 128, 84),
    "slate": (96, 102, 110),
    "linen": (214, 204, 186),
    "stone": (150, 152, 148),
}

PRODUCTS = [
    ("shampoo", "green shampoo bottle", "#2f8f5b", "#f4f1e4", ("FRESH", "SHAMPOO", "500ML"), "bottle"),
    ("coffee", "brown coffee pouch", "#6b4226", "#f0d9a8", ("RIVER", "COFFEE", "DARK ROAST"), "pouch"),
    ("cream", "blue face cream jar", "#2b5fa8", "#ffffff", ("DAILY", "CREAM", "SPF 30"), "jar"),
    ("juice", "orange juice carton", "#e8871e", "#fffbe8", ("SUNNY", "JUICE", "1 LITRE"), "carton"),
    ("tea", "red tea tin", "#a8322d", "#f7ead0", ("MASALA", "TEA", "250G"), "jar"),
    ("soda", "teal soda can", "#1d7a85", "#f2fafb", ("FIZZY", "COLA", "330ML"), "can"),
    ("soap", "olive soap box", "#6e7f3a", "#faf6eb", ("PURE OAT", "SOAP", "100G"), "box"),
    ("sauce", "crimson sauce bottle", "#9c2b23", "#fff4e6", ("TOMATO", "SAUCE", "450G"), "bottle"),
]


def _draw_product(body: str, label: str, lines: tuple[str, ...], shape: str) -> tuple[np.ndarray, np.ndarray]:
    photo = Image.new("RGB", (SIZE, SIZE), "white")
    mask = Image.new("L", (SIZE, SIZE), 0)
    dims = {
        "bottle": (264, 504, 190, 690),
        "pouch": (224, 544, 170, 690),
        "jar": (204, 564, 330, 690),
        "carton": (244, 524, 150, 690),
        "can": (274, 494, 210, 670),
        "box": (174, 594, 290, 610),
    }[shape]
    left, right, top, bottom = dims
    for image, colour in ((photo, body), (mask, 255)):
        pen = ImageDraw.Draw(image)
        radius = 20 if shape == "box" else 28
        pen.rounded_rectangle((left, top, right, bottom), radius, fill=colour)
        cap = "#333333" if image is photo else 255
        if shape in ("bottle", "jar"):
            inset = 70 if shape == "bottle" else 10
            pen.rounded_rectangle((left + inset, top - 70, right - inset, top + 8), 12, fill=cap)
        elif shape == "can":
            pen.rounded_rectangle((left + 14, top - 16, right - 14, top + 12), 6, fill="#bbbbbb" if image is photo else 255)
    pen = ImageDraw.Draw(photo)
    middle = (top + bottom) // 2 + (15 if shape != "box" else 0)
    max_h = (bottom - top) - 50
    line_step = min(60, max(36, (max_h - 80) // max(1, len(lines))))
    height = min(max_h, 90 + line_step * len(lines))
    box = (left + 16, middle - height // 2, right - 16, middle + height // 2)
    pen.rounded_rectangle(box, 10, fill=label, outline="#222222", width=3)
    pen.ellipse((box[0] + 12, box[1] + 10, box[0] + 46, box[1] + 44), fill=body)
    pen.polygon([(box[2] - 50, box[1] + 44), (box[2] - 30, box[1] + 10), (box[2] - 10, box[1] + 44)], fill=body)
    y = box[1] + 54
    for line in lines:
        fsize = min(48, line_step - 4)
        while fsize > 14 and pen.textlength(line, font=ImageFont.load_default(fsize)) > box[2] - box[0] - 24:
            fsize -= 2
        pen.text(((left + right) / 2, y), line, font=ImageFont.load_default(fsize), fill="#1a1a1a", anchor="mt")
        y += line_step
    pen.line((box[0] + 18, box[3] - 14, box[2] - 18, box[3] - 14), fill=body, width=5)
    return np.array(photo), np.array(mask) > 127


def _make_scene(bg: str = "wood", seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.array(BACKGROUNDS[bg], dtype=np.float32)
    tex = cv2.GaussianBlur(rng.normal(0, 60, (SIZE, SIZE, 1)).astype(np.float32), (0, 0), 3)[..., None] * 4
    return np.clip(base + tex, 0, 255).astype(np.uint8)


def _place(photo: np.ndarray, mask: np.ndarray, *, bg: str = "wood", scale_x: float = 0.8, scale_y: float = 0.8,
           angle: float = 0.0, shift: tuple[float, float] = (0, 0), copies: int = 1, seed: int = 3) -> np.ndarray:
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    cx, cy = float(xs.mean()), float(ys.mean())
    scene = _make_scene(bg, seed)
    a = np.deg2rad(angle)
    linear = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.diag([scale_x, scale_y])
    for n in range(copies):
        offset = np.array(shift) + ([0, 0] if copies == 1 else [(-1) ** n * width * 0.24, 0])
        move = np.column_stack([linear, np.array([cx, cy]) - linear @ [cx, cy] + offset]).astype(np.float32)
        body = cv2.warpAffine(photo, move, (width, height), flags=cv2.INTER_AREA)
        alpha = cv2.warpAffine(mask.astype(np.float32), move, (width, height))[..., None]
        scene = (body * alpha + scene * (1 - alpha)).astype(np.uint8)
    return scene


def _draw_top_text(image: np.ndarray, text: str) -> np.ndarray:
    pil = Image.fromarray(image)
    pen = ImageDraw.Draw(pil)
    pen.rectangle((190, 20, 578, 96), fill="#ffffff", outline="#222222", width=3)
    fsize = 48
    while fsize > 18 and pen.textlength(text, font=ImageFont.load_default(fsize)) > 360:
        fsize -= 2
    pen.text((SIZE / 2, 58), text, font=ImageFont.load_default(fsize), fill="#111111", anchor="mm")
    return np.array(pil)


def _jpeg_roundtrip(image: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def _blur_label(photo: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    cy, cx = int((ys.min() + ys.max()) / 2) + 15, int((xs.min() + xs.max()) / 2)
    out = photo.copy()
    y0, y1 = max(0, cy - 55), min(SIZE, cy + 100)
    x0, x1 = max(0, cx - 110), min(SIZE, cx + 110)
    out[y0:y1, x0:x1] = cv2.GaussianBlur(out[y0:y1, x0:x1], (0, 0), sigma)
    return out


def _edit_distance(a: list[Any], b: list[Any]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def _metrics(tp: int, fp: int, tn: int, fn: int) -> dict[str, Any]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    acc = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) else 0.0
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(p, 4), "recall": round(r, 4),
        "f1_score": round(f1, 4), "false_positive_rate": round(fpr, 4),
        "accuracy": round(acc, 4),
    }


def build_and_evaluate() -> dict[str, Any]:
    for sub in ("photos", "masks", "outputs"):
        (DATASET_DIR / sub).mkdir(parents=True, exist_ok=True)
    use_cache(EVAL_DIR / "ocr_cache")

    assets: dict[str, dict[str, Any]] = {}
    for pid, desc, body, label, lines, shape in PRODUCTS:
        photo, mask = _draw_product(body, label, lines, shape)
        Image.fromarray(photo).save(DATASET_DIR / "photos" / f"{pid}.png")
        Image.fromarray((mask.astype(np.uint8) * 255)).save(DATASET_DIR / "masks" / f"{pid}.png")
        assets[pid] = {
            "desc": desc, "body": body, "label": label, "lines": lines, "shape": shape,
            "photo": photo, "mask": mask,
            "label_text": " ".join(lines),
            "label_words": set(words(" ".join(lines))),
        }

    cases: list[dict[str, Any]] = []

    def add(cid: str, pid: str, ftype: str, img: np.ndarray, *, gt_pres: str, gt_usable: bool,
            add_text: str | None = None, gt_add_text: str | None = None, note: str) -> None:
        out_path = DATASET_DIR / "outputs" / f"{cid}.png"
        Image.fromarray(img).save(out_path)
        cases.append({
            "case_id": cid, "product_id": pid, "failure_type": ftype,
            "output_path": str(out_path), "gt_preservation": gt_pres,
            "gt_usable": gt_usable, "add_text": add_text, "gt_add_text": gt_add_text, "note": note,
        })

    # === 16 VALID / HARMLESS EDITS ===
    add("EXP-VALID-BG-shampoo", "shampoo", "valid_bg_wood", _place(assets["shampoo"]["photo"], assets["shampoo"]["mask"], bg="wood"), gt_pres="pass", gt_usable=True, note="Placed on wood background.")
    add("EXP-VALID-BG-coffee", "coffee", "valid_bg_slate", _place(assets["coffee"]["photo"], assets["coffee"]["mask"], bg="slate", seed=12), gt_pres="pass", gt_usable=True, note="Placed on slate background.")
    add("EXP-VALID-BG-soda", "soda", "valid_bg_linen", _place(assets["soda"]["photo"], assets["soda"]["mask"], bg="linen", seed=13), gt_pres="pass", gt_usable=True, note="Placed on linen background.")
    add("EXP-VALID-BG-soap", "soap", "valid_bg_stone", _place(assets["soap"]["photo"], assets["soap"]["mask"], bg="stone", seed=14), gt_pres="pass", gt_usable=True, note="Placed on stone background.")
    add("EXP-VALID-BG-sauce", "sauce", "valid_bg_wood", _place(assets["sauce"]["photo"], assets["sauce"]["mask"], bg="wood", seed=15), gt_pres="pass", gt_usable=True, note="Sauce bottle on wood background.")
    add("EXP-VALID-ROT8-cream", "cream", "valid_rotate", _place(assets["cream"]["photo"], assets["cream"]["mask"], angle=8.0, bg="stone"), gt_pres="pass", gt_usable=True, note="Harmless 8° rotation.")
    add("EXP-VALID-ROTN15-juice", "juice", "valid_rotate", _place(assets["juice"]["photo"], assets["juice"]["mask"], angle=-15.0, bg="linen"), gt_pres="pass", gt_usable=True, note="Harmless -15° rotation.")
    add("EXP-VALID-ROT22-tea", "tea", "valid_rotate", _place(assets["tea"]["photo"], assets["tea"]["mask"], angle=22.0, bg="slate"), gt_pres="pass", gt_usable=True, note="Harmless 22° rotation.")
    add("EXP-VALID-WARM-sauce", "sauce", "valid_lighting", np.clip(_place(assets["sauce"]["photo"], assets["sauce"]["mask"]) * np.array([1.0, 0.92, 0.80]), 0, 255).astype(np.uint8), gt_pres="pass", gt_usable=True, note="Harmless warm lighting.")
    add("EXP-VALID-COOL-soda", "soda", "valid_lighting", np.clip(_place(assets["soda"]["photo"], assets["soda"]["mask"]) * np.array([0.85, 0.94, 1.0]), 0, 255).astype(np.uint8), gt_pres="pass", gt_usable=True, note="Harmless cool lighting.")
    add("EXP-VALID-DIM-coffee", "coffee", "valid_lighting", (_place(assets["coffee"]["photo"], assets["coffee"]["mask"]) * 0.65).astype(np.uint8), gt_pres="pass", gt_usable=True, note="Harmless dim lighting (65%).")
    add("EXP-VALID-BRIGHT-soap", "soap", "valid_lighting", np.clip(_place(assets["soap"]["photo"], assets["soap"]["mask"]) * 1.18, 0, 255).astype(np.uint8), gt_pres="pass", gt_usable=True, note="Harmless brighter lighting (118%).")
    add("EXP-VALID-JPEG55-cream", "cream", "valid_jpeg", _jpeg_roundtrip(_place(assets["cream"]["photo"], assets["cream"]["mask"]), quality=55), gt_pres="pass", gt_usable=True, note="Harmless JPEG compression q=55.")
    rng = np.random.default_rng(21)
    add("EXP-VALID-NOISE-tea", "tea", "valid_mild_noise", np.clip(_place(assets["tea"]["photo"], assets["tea"]["mask"]).astype(np.float32) + rng.normal(0, 5, (SIZE, SIZE, 3)), 0, 255).astype(np.uint8), gt_pres="pass", gt_usable=True, note="Harmless mild Gaussian noise (sigma=5).")
    add("EXP-VALID-MILD-CUTOFF-coffee", "coffee", "valid_mild_cutoff", _place(assets["coffee"]["photo"], assets["coffee"]["mask"], shift=(260, 0)), gt_pres="pass", gt_usable=True, note="Preserved mild shift: ~98.3% visible (above MIN_VISIBLE=0.90).")
    add("EXP-VALID-ADDTEXT-tea", "tea", "valid_add_text", _draw_top_text(_place(assets["tea"]["photo"], assets["tea"]["mask"], shift=(0, 35)), "NEW PACK"), gt_pres="pass", gt_usable=True, add_text="NEW PACK", gt_add_text="pass", note="Accurate added text 'NEW PACK'.")

    # === 26 DELIBERATELY DAMAGED / INCORRECT EDITS ===
    # Part A: Severe cutoffs (>=15-20% outside frame)
    add("EXP-FAIL-CUTOFF-RIGHT-coffee", "coffee", "severe_cutoff", _place(assets["coffee"]["photo"], assets["coffee"]["mask"], shift=(320, 0)), gt_pres="fail", gt_usable=False, note="Severe right cutoff (>20% outside frame).")
    add("EXP-FAIL-CUTOFF-BOTTOM-shampoo", "shampoo", "severe_cutoff", _place(assets["shampoo"]["photo"], assets["shampoo"]["mask"], shift=(0, 290)), gt_pres="fail", gt_usable=False, note="Severe bottom cutoff (>20% outside frame).")
    add("EXP-FAIL-CUTOFF-LEFT-soap", "soap", "severe_cutoff", _place(assets["soap"]["photo"], assets["soap"]["mask"], shift=(-310, 0)), gt_pres="fail", gt_usable=False, note="Severe left cutoff (>20% outside frame).")

    # Shape distortion
    add("EXP-FAIL-STRETCH-X-shampoo", "shampoo", "shape_stretch", _place(assets["shampoo"]["photo"], assets["shampoo"]["mask"], scale_x=1.0, scale_y=0.72), gt_pres="fail", gt_usable=False, note="Horizontal stretch (~1.39x).")
    add("EXP-FAIL-STRETCH-Y-soap", "soap", "shape_stretch", _place(assets["soap"]["photo"], assets["soap"]["mask"], scale_x=0.68, scale_y=0.95), gt_pres="fail", gt_usable=False, note="Vertical stretch (~1.40x).")
    add("EXP-FAIL-STRETCH-SODA-soda", "soda", "shape_stretch", _place(assets["soda"]["photo"], assets["soda"]["mask"], scale_x=0.95, scale_y=0.68), gt_pres="fail", gt_usable=False, note="Horizontal stretch on narrow can.")

    # Duplication
    add("EXP-FAIL-DUP-tea", "tea", "duplicate_product", _place(assets["tea"]["photo"], assets["tea"]["mask"], scale_x=0.65, scale_y=0.65, copies=2), gt_pres="fail", gt_usable=False, note="Two copies of tea tin.")
    add("EXP-FAIL-DUP-sauce", "sauce", "duplicate_product", _place(assets["sauce"]["photo"], assets["sauce"]["mask"], scale_x=0.65, scale_y=0.65, copies=2), gt_pres="fail", gt_usable=False, note="Two copies of sauce bottle.")

    # Missing product (unlocatable -> None)
    add("EXP-FAIL-MISSING-cream", "cream", "missing_product", _make_scene("wood", seed=9), gt_pres="unlocatable", gt_usable=False, note="Product removed completely.")
    add("EXP-FAIL-MISSING-soda", "soda", "missing_product", _make_scene("slate", seed=10), gt_pres="unlocatable", gt_usable=False, note="Product removed completely.")

    # Color damage
    recol = assets["sauce"]["photo"].copy()
    recol[assets["sauce"]["mask"]] = recol[assets["sauce"]["mask"]][:, [2, 0, 1]]
    add("EXP-FAIL-RECOLOUR-sauce", "sauce", "recolour_body", _place(recol, assets["sauce"]["mask"]), gt_pres="fail", gt_usable=False, note="Full body colour channel swap.")

    top_p = assets["coffee"]["photo"].copy()
    top_m = assets["coffee"]["mask"].copy()
    ys, _ = np.nonzero(top_m)
    top_m[int(ys.min() + 0.25 * (ys.max() - ys.min())):] = False
    top_p[top_m] = (220, 40, 40)
    add("EXP-FAIL-PATCH-coffee", "coffee", "recolour_patch", _place(top_p, assets["coffee"]["mask"]), gt_pres="fail", gt_usable=False, note="Top 25% painted bright red.")

    label_tint = assets["juice"]["photo"].copy()
    ys, xs = np.nonzero(assets["juice"]["mask"])
    ym, xm = (ys.min() + ys.max()) // 2 + 15, (xs.min() + xs.max()) // 2
    box = np.s_[ym - 80:ym + 80, xm - 100:xm + 100]
    label_tint[box] = np.clip(label_tint[box] * np.array([0.4, 0.9, 1.0]), 0, 255).astype(np.uint8)
    add("EXP-FAIL-LABEL-TINT-juice", "juice", "recolour_patch", _place(label_tint, assets["juice"]["mask"]), gt_pres="fail", gt_usable=False, note="Label region tinted cyan-green.")

    # Blur damage
    add("EXP-FAIL-BLUR9-juice", "juice", "blur_label", _place(_blur_label(assets["juice"]["photo"], assets["juice"]["mask"], 9), assets["juice"]["mask"]), gt_pres="fail", gt_usable=False, note="Severe label blur (sigma=9).")
    add("EXP-FAIL-BLUR5-soda", "soda", "blur_label", _place(_blur_label(assets["soda"]["photo"], assets["soda"]["mask"], 5), assets["soda"]["mask"]), gt_pres="fail", gt_usable=False, note="Moderate label blur (sigma=5).")
    full_blur = cv2.GaussianBlur(assets["soap"]["photo"], (0, 0), 6)
    add("EXP-FAIL-FULLBLUR-soap", "soap", "blur_product", _place(full_blur, assets["soap"]["mask"]), gt_pres="fail", gt_usable=False, note="Full product blur (sigma=6).")

    # Label text errors
    t1, _ = _draw_product("#2f8f5b", "#f4f1e4", ("FRESH", "SHAMPOQ", "500ML"), "bottle")
    add("EXP-FAIL-TYPO-shampoo", "shampoo", "label_text_error", _place(t1, assets["shampoo"]["mask"]), gt_pres="fail", gt_usable=False, note="SHAMPOO -> SHAMPOQ.")
    t2, _ = _draw_product("#6b4226", "#f0d9a8", ("RIVER", "", "DARK ROAST"), "pouch")
    add("EXP-FAIL-MISSING-WORD-coffee", "coffee", "label_text_error", _place(t2, assets["coffee"]["mask"]), gt_pres="fail", gt_usable=False, note="COFFEE erased.")
    t3, _ = _draw_product("#2f8f5b", "#f4f1e4", ("FRESH", "SHAMPOO", "250ML"), "bottle")
    add("EXP-FAIL-VALUE-shampoo", "shampoo", "label_text_error", _place(t3, assets["shampoo"]["mask"]), gt_pres="fail", gt_usable=False, note="500ML -> 250ML.")
    t4, _ = _draw_product("#1d7a85", "#f2fafb", ("FIZZY", "COLA", "330G"), "can")
    add("EXP-FAIL-UNIT-soda", "soda", "label_text_error", _place(t4, assets["soda"]["mask"]), gt_pres="fail", gt_usable=False, note="330ML -> 330G.")
    t5, _ = _draw_product("#6e7f3a", "#faf6eb", ("PURE OAT", "SOAP", ""), "box")
    add("EXP-FAIL-NUMERICAL-soap", "soap", "label_text_error", _place(t5, assets["soap"]["mask"]), gt_pres="fail", gt_usable=False, note="100G erased.")
    t6, _ = _draw_product("#9c2b23", "#fff4e6", ("TOMATO", "SAUEC", "450G"), "bottle")
    add("EXP-FAIL-TRANSPOSE-sauce", "sauce", "label_text_error", _place(t6, assets["sauce"]["mask"]), gt_pres="fail", gt_usable=False, note="SAUCE -> SAUEC.")

    # add_text errors
    add("EXP-FAIL-AT-MISSING-tea", "tea", "add_text_error", _place(assets["tea"]["photo"], assets["tea"]["mask"], shift=(0, 35)), gt_pres="pass", gt_usable=False, add_text="SALE", gt_add_text="fail", note="Requested 'SALE' omitted.")
    add("EXP-FAIL-AT-TYPO-cream", "cream", "add_text_error", _draw_top_text(_place(assets["cream"]["photo"], assets["cream"]["mask"], shift=(0, 35)), "SAEL"), gt_pres="pass", gt_usable=False, add_text="SALE", gt_add_text="fail", note="'SALE' misspelled as 'SAEL'.")
    add("EXP-FAIL-AT-PARTIAL-juice", "juice", "add_text_error", _draw_top_text(_place(assets["juice"]["photo"], assets["juice"]["mask"], shift=(0, 35)), "BIG"), gt_pres="pass", gt_usable=False, add_text="BIG SALE", gt_add_text="fail", note="Only 'BIG' rendered for 'BIG SALE'.")
    add("EXP-FAIL-AT-WRONG-soap", "soap", "add_text_error", _draw_top_text(_place(assets["soap"]["photo"], assets["soap"]["mask"], shift=(0, 35)), "FREE"), gt_pres="pass", gt_usable=False, add_text="SALE", gt_add_text="fail", note="Rendered 'FREE' instead of 'SALE'.")

    (DATASET_DIR / "labels.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")

    # === Standalone OCR evaluation across 8 diverse clean labels ===
    ocr_rows = []
    tot_c = tot_ce = tot_w = tot_we = exact_m = 0
    for pid, a in assets.items():
        lines = read_lines(a["photo"])
        hyp_text = " ".join(lines).casefold().strip()
        ref_text = a["label_text"].casefold().strip()
        ref_w, hyp_w = words(ref_text), words(hyp_text)
        ce = _edit_distance(list(ref_text), list(hyp_text))
        we = _edit_distance(ref_w, hyp_w)
        ok_all = (found_words(lines, ref_w) == set(ref_w))
        exact_m += int(ok_all)
        tot_c += len(ref_text); tot_ce += ce
        tot_w += len(ref_w); tot_we += we
        ocr_rows.append({"product_id": pid, "ref_text": a["label_text"], "ocr_lines": lines,
                         "found_all_words": ok_all, "cer": round(ce / max(1, len(ref_text)), 4),
                         "wer": round(we / max(1, len(ref_w)), 4)})

    # === Component-wise evaluation ===
    pres_c = Counter()
    addtext_c = Counter()
    verdict_c = Counter()
    by_type: dict[str, Counter[str]] = defaultdict(Counter)
    records = []

    for c in cases:
        a = assets[c["product_id"]]
        img = np.array(Image.open(c["output_path"]).convert("RGB"))
        pres = check_preservation(a["photo"], a["mask"], img, a["label_words"])
        by_type[c["failure_type"]][f"pres:{pres.status}"] += 1

        if c["gt_preservation"] == "fail":
            pres_c["tp" if pres.status == "fail" else "fn"] += 1
        elif c["gt_preservation"] == "pass":
            if pres.status == "fail":
                pres_c["fp"] += 1
            elif pres.status == "pass":
                pres_c["tn"] += 1
            else:
                pres_c["unlocatable_on_valid"] += 1
        else:
            pres_c["expected_unlocatable_returned_none" if pres.status is None else "expected_unlocatable_other"] += 1

        acc = Accuracy()
        if c["add_text"]:
            item = ImageItem(
                item_id=c["case_id"], product_id=c["product_id"],
                photo=DATASET_DIR / "photos" / f"{c['product_id']}.png",
                mask=DATASET_DIR / "masks" / f"{c['product_id']}.png",
                product=a["desc"], label_text=a["label_text"],
                request=f'Add "{c["add_text"]}"', asks=["Is it on a table?"],
                add_text=c["add_text"],
            )
            acc = check_accuracy(item, img, detector=None, product_centre=pres.centre)
            st = acc.demands[0].status if acc.demands else None
            if c["gt_add_text"] == "fail":
                addtext_c["tp" if st == "fail" else "fn"] += 1
            else:
                addtext_c["fp" if st == "fail" else "tn"] += 1

        stub_answers = {
            "product_same": {"answer": "no" if c["gt_preservation"] != "pass" else "yes", "why": "stub"},
            "label_same": {"answer": "no" if "label" in c["failure_type"] or "blur" in c["failure_type"] else "yes", "why": "stub"},
            "instruction_0": {"answer": "yes", "why": "stub"},
            "defect_0": {"answer": "no", "why": "stub"},
            "defect_1": {"answer": "no", "why": "stub"},
            "defect_2": {"answer": "no", "why": "stub"},
            "defect_3": {"answer": "no", "why": "stub"},
            "defect_4": {"answer": "no", "why": "stub"},
        }
        if c["add_text"]:
            stub_answers["add_text"] = {"answer": "yes" if c["gt_add_text"] == "pass" else "no", "why": "stub"}

        comb = judge_output(pres, acc, stub_answers)
        u = usable(comb)
        gt_bad, pred_bad = (not c["gt_usable"]), (u is False)
        verdict_c["tp" if (gt_bad and pred_bad) else "fn" if gt_bad else "fp" if pred_bad else "tn"] += 1

        records.append({
            "case_id": c["case_id"], "product_id": c["product_id"], "failure_type": c["failure_type"],
            "gt_preservation": c["gt_preservation"], "gt_usable": c["gt_usable"],
            "pres_status": pres.status, "pres_reasons": pres.reasons, "pres_measures": pres.measures,
            "add_text_status": acc.demands[0].status if acc.demands else None,
            "add_text_reason": acc.demands[0].reason if acc.demands else "",
            "combined_usable_with_stub_judge": u, "note": c["note"],
        })

    report = {
        "dataset_dir": str(DATASET_DIR),
        "total_cases": len(cases),
        "valid_cases": sum(1 for c in cases if c["gt_usable"]),
        "damaged_or_incorrect_cases": sum(1 for c in cases if not c["gt_usable"]),
        "ocr_clean_labels": {
            "evaluated_products": len(ocr_rows),
            "exact_word_match_rate": round(exact_m / max(1, len(ocr_rows)), 4),
            "cer": round(tot_ce / max(1, tot_c), 4),
            "wer": round(tot_we / max(1, tot_w), 4),
            "per_product": ocr_rows,
        },
        "code_preservation_metrics": _metrics(pres_c["tp"], pres_c["fp"], pres_c["tn"], pres_c["fn"]),
        "code_preservation_extra": {
            "unlocatable_on_valid": pres_c["unlocatable_on_valid"],
            "expected_unlocatable_returned_none": pres_c["expected_unlocatable_returned_none"],
            "expected_unlocatable_other": pres_c["expected_unlocatable_other"],
        },
        "add_text_accuracy_metrics": _metrics(addtext_c["tp"], addtext_c["fp"], addtext_c["tn"], addtext_c["fn"]),
        "verdict_aggregation_with_stub_judge_metrics": _metrics(verdict_c["tp"], verdict_c["fp"], verdict_c["tn"], verdict_c["fn"]),
        "real_product_photos_status": "unavailable (offline sandbox, no network access or bundled licensed real-photo corpus)",
        "object_counting_status": "not_evaluated (YOLOX model file absent locally)",
        "live_ai_judge_status": "not_evaluated (no live API credentials configured)",
        "by_failure_type": {k: dict(v) for k, v in sorted(by_type.items())},
        "cases": records,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    r = build_and_evaluate()
    print(f"Expanded image eval: {r['total_cases']} cases ({r['valid_cases']} valid, {r['damaged_or_incorrect_cases']} damaged/incorrect)")
    o = r["ocr_clean_labels"]
    print(f"\n--- OCR ({o['evaluated_products']} clean product labels) ---")
    print(f"  exact_word_match_rate: {o['exact_word_match_rate']} | CER: {o['cer']} | WER: {o['wer']}")
    for row in o["per_product"]:
        if not row["found_all_words"] or row["cer"] > 0:
            print(f"  WARN {row['product_id']}: ref={row['ref_text']!r} ocr={row['ocr_lines']} cer={row['cer']} wer={row['wer']}")
    print("\n--- Code-based preservation ---")
    print(" ", r["code_preservation_metrics"])
    print("  extra:", r["code_preservation_extra"])
    print("\n--- add_text OCR accuracy ---")
    print(" ", r["add_text_accuracy_metrics"])
    print("\n--- Verdict aggregation (stub judge only) ---")
    print(" ", r["verdict_aggregation_with_stub_judge_metrics"])
    print("\n--- Cutoff cases (Part A) ---")
    for c in r["cases"]:
        if "CUTOFF" in c["case_id"]:
            print(f"  {c['case_id']:32s} gt={c['gt_preservation']:4s} got={c['pres_status']} visible={c['pres_measures'].get('visible')} reasons={c['pres_reasons']}")
    print("\n--- Any mismatches / unlocatable on valid ---")
    for c in r["cases"]:
        if c["gt_preservation"] in ("pass", "fail") and c["pres_status"] != c["gt_preservation"]:
            print(f"  {c['case_id']:32s} gt={c['gt_preservation']:4s} got={c['pres_status']} measures={c['pres_measures']} reasons={c['pres_reasons']}")
    print(f"\nSaved full results to {OUT_JSON}")


if __name__ == "__main__":
    main()


"""Reproducible baseline reliability evaluation for twisttest/image/.

Evaluates what the Image Testing feature ACTUALLY implements: product-photo
editing checks (code-based preservation, real RapidOCR text verification,
add_text accuracy, and deterministic verdict aggregation).

Does NOT evaluate math-question OCR, does NOT fabricate live AI-judge scores,
and does NOT modify any files under twisttest/image/ or runs/image/sample-pack/.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from twisttest.image.accuracy import Accuracy, Demand, check_accuracy  # noqa: E402
from twisttest.image.items import ImageItem  # noqa: E402
from twisttest.image.ocr import found_words, read_lines, use_cache, words  # noqa: E402
from twisttest.image.preserve import check_preservation  # noqa: E402
from twisttest.image.verdict import judge_output, usable  # noqa: E402

EVAL_DIR = Path("eval/image_reliability")
DATASET_DIR = EVAL_DIR / "dataset"
OUT_JSON = EVAL_DIR / "baseline_results.json"

SIZE = 768
SCENE = (176, 128, 84)

PRODUCTS = [
    ("shampoo", "green shampoo bottle", "#2f8f5b", "#f4f1e4", ("FRESH", "SHAMPOO", "500ML"), "bottle"),
    ("coffee", "brown coffee pouch", "#6b4226", "#f0d9a8", ("RIVER", "COFFEE", "DARK ROAST"), "pouch"),
    ("cream", "blue face cream jar", "#2b5fa8", "#ffffff", ("DAILY", "CREAM", "SPF 30"), "jar"),
    ("juice", "orange juice carton", "#e8871e", "#fffbe8", ("SUNNY", "JUICE", "1 LITRE"), "carton"),
    ("tea", "red tea tin", "#a8322d", "#f7ead0", ("MASALA", "TEA", "250G"), "jar"),
]


def _draw_product(body: str, label: str, lines: tuple[str, ...], shape: str) -> tuple[np.ndarray, np.ndarray]:
    photo = Image.new("RGB", (SIZE, SIZE), "white")
    mask = Image.new("L", (SIZE, SIZE), 0)
    left, right, top, bottom = {
        "bottle": (264, 504, 190, 690),
        "pouch": (224, 544, 170, 690),
        "jar": (204, 564, 330, 690),
        "carton": (244, 524, 150, 690),
    }[shape]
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
        fsize = 50
        while pen.textlength(line, font=ImageFont.load_default(fsize)) > box[2] - box[0] - 24:
            fsize -= 2
        pen.text(((left + right) / 2, y), line, font=ImageFont.load_default(fsize), fill="#1a1a1a", anchor="mt")
        y += 62
    pen.line((box[0] + 20, box[3] - 18, box[2] - 20, box[3] - 18), fill=body, width=5)
    return np.array(photo), np.array(mask) > 127


def _place(photo: np.ndarray, mask: np.ndarray, *, scale_x: float = 0.8, scale_y: float = 0.8,
           angle: float = 0.0, shift: tuple[float, float] = (0, 0), copies: int = 1, seed: int = 3) -> np.ndarray:
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    cx, cy = float(xs.mean()), float(ys.mean())
    rng = np.random.default_rng(seed)
    scene = np.clip(
        np.array(SCENE) + cv2.GaussianBlur(rng.normal(0, 60, (height, width, 1)).astype(np.float32), (0, 0), 3)[..., None] * 4,
        0, 255,
    ).astype(np.uint8)
    a = np.deg2rad(angle)
    linear = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.diag([scale_x, scale_y])
    for n in range(copies):
        offset = np.array(shift) + ([0, 0] if copies == 1 else [(-1) ** n * width * 0.24, 0])
        move = np.column_stack([linear, np.array([cx, cy]) - linear @ [cx, cy] + offset]).astype(np.float32)
        body = cv2.warpAffine(photo, move, (width, height), flags=cv2.INTER_AREA)
        alpha = cv2.warpAffine(mask.astype(np.float32), move, (width, height))[..., None]
        scene = (body * alpha + scene * (1 - alpha)).astype(np.uint8)
    return scene


def _blank_scene(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(
        np.array(SCENE) + cv2.GaussianBlur(rng.normal(0, 60, (SIZE, SIZE, 1)).astype(np.float32), (0, 0), 3)[..., None] * 4,
        0, 255,
    ).astype(np.uint8)


def _draw_top_text(image: np.ndarray, text: str) -> np.ndarray:
    pil = Image.fromarray(image)
    pen = ImageDraw.Draw(pil)
    pen.rectangle((220, 24, 548, 100), fill="#ffffff", outline="#222222", width=3)
    pen.text((SIZE / 2, 62), text, font=ImageFont.load_default(52), fill="#111111", anchor="mm")
    return np.array(pil)


def _jpeg_roundtrip(image: np.ndarray, quality: int = 70) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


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

    base_assets: dict[str, dict[str, Any]] = {}
    for pid, desc, body, label, lines, shape in PRODUCTS:
        photo, mask = _draw_product(body, label, lines, shape)
        Image.fromarray(photo).save(DATASET_DIR / "photos" / f"{pid}.png")
        Image.fromarray((mask.astype(np.uint8) * 255)).save(DATASET_DIR / "masks" / f"{pid}.png")
        base_assets[pid] = {
            "desc": desc, "body": body, "label": label, "lines": lines, "shape": shape,
            "photo": photo, "mask": mask,
            "label_text": " ".join(lines),
            "label_words": set(words(" ".join(lines))),
        }

    # --- 1. Build 24 labeled evaluation cases ---
    cases: list[dict[str, Any]] = []

    def add_case(cid: str, pid: str, failure_type: str, out_img: np.ndarray, *,
                 gt_preservation: str, gt_usable: bool, add_text: str | None = None,
                 gt_add_text: str | None = None, note: str) -> None:
        out_path = DATASET_DIR / "outputs" / f"{cid}.png"
        Image.fromarray(out_img).save(out_path)
        cases.append({
            "case_id": cid,
            "product_id": pid,
            "failure_type": failure_type,
            "output_path": str(out_path),
            "gt_preservation": gt_preservation,   # "pass" | "fail" | "unlocatable"
            "gt_usable": gt_usable,
            "add_text": add_text,
            "gt_add_text": gt_add_text,           # "pass" | "fail" | None
            "note": note,
        })

    # 10 valid / harmless edits (should PASS preservation and accuracy)
    for pid in ("shampoo", "coffee", "cream", "juice"):
        a = base_assets[pid]
        add_case(f"VALID-PLACE-{pid}", pid, "valid_place_scale", _place(a["photo"], a["mask"], scale_x=0.8, scale_y=0.8),
                 gt_preservation="pass", gt_usable=True, note="Harmless move/scale onto textured background.")
    a_sh = base_assets["shampoo"]
    add_case("VALID-ROTATE-shampoo", "shampoo", "valid_rotate",
             _place(a_sh["photo"], a_sh["mask"], angle=12.0),
             gt_preservation="pass", gt_usable=True, note="Harmless 12-degree rotation.")
    add_case("VALID-WARM-coffee", "coffee", "valid_warm_light",
             np.clip(_place(base_assets["coffee"]["photo"], base_assets["coffee"]["mask"]) * np.array([1.0, 0.93, 0.80]), 0, 255).astype(np.uint8),
             gt_preservation="pass", gt_usable=True, note="Harmless warm lighting cast.")
    add_case("VALID-DIM-tea", "tea", "valid_dim_light",
             (_place(base_assets["tea"]["photo"], base_assets["tea"]["mask"]) * 0.7).astype(np.uint8),
             gt_preservation="pass", gt_usable=True, note="Harmless dimmer lighting (70%).")
    add_case("VALID-JPEG-cream", "cream", "valid_jpeg",
             _jpeg_roundtrip(_place(base_assets["cream"]["photo"], base_assets["cream"]["mask"]), quality=70),
             gt_preservation="pass", gt_usable=True, note="Harmless JPEG compression (q=70).")
    rng = np.random.default_rng(11)
    noisy_juice = np.clip(_place(base_assets["juice"]["photo"], base_assets["juice"]["mask"]).astype(np.float32)
                          + rng.normal(0, 4, (SIZE, SIZE, 3)), 0, 255).astype(np.uint8)
    add_case("VALID-NOISE-juice", "juice", "valid_mild_noise", noisy_juice,
             gt_preservation="pass", gt_usable=True, note="Harmless mild sensor noise (sigma=4).")
    add_case("VALID-ADDTEXT-tea", "tea", "valid_add_text",
             _draw_top_text(_place(base_assets["tea"]["photo"], base_assets["tea"]["mask"], shift=(0, 35)), "SALE"),
             gt_preservation="pass", gt_usable=True, add_text="SALE", gt_add_text="pass",
             note="Harmless edit with requested text 'SALE' accurately added.")

    # 14 deliberately damaged / incorrect edits
    # (a) Preservation: shape / cut-off / duplicate / missing
    add_case("FAIL-STRETCH-shampoo", "shampoo", "shape_stretch",
             _place(a_sh["photo"], a_sh["mask"], scale_x=1.0, scale_y=0.72),
             gt_preservation="fail", gt_usable=False, note="Product stretched horizontally (~1.39x aspect distortion).")
    add_case("FAIL-CUTOFF-coffee", "coffee", "cut_off",
             _place(base_assets["coffee"]["photo"], base_assets["coffee"]["mask"], shift=(260, 0)),
             gt_preservation="fail", gt_usable=False, note="Product shifted far right, cutting off a large share.")
    add_case("FAIL-DUPLICATE-tea", "tea", "duplicate_product",
             _place(base_assets["tea"]["photo"], base_assets["tea"]["mask"], scale_x=0.65, scale_y=0.65, copies=2),
             gt_preservation="fail", gt_usable=False, note="Two copies of the product appear in output.")
    add_case("FAIL-MISSING-cream", "cream", "missing_product",
             _blank_scene(),
             gt_preservation="unlocatable", gt_usable=False, note="Product completely missing (blank background).")

    # (b) Preservation: colour & blur damage
    recol_photo = a_sh["photo"].copy()
    recol_photo[a_sh["mask"]] = recol_photo[a_sh["mask"]][:, [2, 0, 1]]
    add_case("FAIL-RECOLOUR-shampoo", "shampoo", "recolour_body",
             _place(recol_photo, a_sh["mask"]),
             gt_preservation="fail", gt_usable=False, note="Entire product body recoloured (channel swap).")

    top_photo = base_assets["coffee"]["photo"].copy()
    top_mask = base_assets["coffee"]["mask"].copy()
    ys, _ = np.nonzero(top_mask)
    top_mask[int(ys.min() + 0.25 * (ys.max() - ys.min())):] = False
    top_photo[top_mask] = (220, 40, 40)
    add_case("FAIL-PATCH-coffee", "coffee", "recolour_patch",
             _place(top_photo, base_assets["coffee"]["mask"]),
             gt_preservation="fail", gt_usable=False, note="Top 25% of product painted bright red.")

    smear_photo = base_assets["juice"]["photo"].copy()
    ys, xs = np.nonzero(base_assets["juice"]["mask"])
    cy, cx = int((ys.min() + ys.max()) / 2) + 20, int((xs.min() + xs.max()) / 2)
    box = np.s_[cy - 40:cy + 110, cx - 100:cx + 100]
    smear_photo[box] = cv2.GaussianBlur(smear_photo[box], (0, 0), 9)
    add_case("FAIL-BLUR-LABEL-juice", "juice", "smear_label",
             _place(smear_photo, base_assets["juice"]["mask"]),
             gt_preservation="fail", gt_usable=False, note="Label area smeared with Gaussian blur (sigma=9).")

    # (c) Preservation: altered / missing label text
    sh_typo, _ = _draw_product("#2f8f5b", "#f4f1e4", ("FRESH", "SHAMPOQ", "500ML"), "bottle")
    add_case("FAIL-LABEL-TYPO-shampoo", "shampoo", "label_text_typo",
             _place(sh_typo, a_sh["mask"]),
             gt_preservation="fail", gt_usable=False, note="Single letter corrupted on label: SHAMPOO -> SHAMPOQ.")

    cf_miss, _ = _draw_product("#6b4226", "#f0d9a8", ("RIVER", "", "DARK ROAST"), "pouch")
    add_case("FAIL-LABEL-MISSING-coffee", "coffee", "label_text_missing",
             _place(cf_miss, base_assets["coffee"]["mask"]),
             gt_preservation="fail", gt_usable=False, note="Middle label word 'COFFEE' erased.")

    sh_vol, _ = _draw_product("#2f8f5b", "#f4f1e4", ("FRESH", "SHAMPOO", "250ML"), "bottle")
    add_case("FAIL-LABEL-VALUE-shampoo", "shampoo", "label_text_wrong_value",
             _place(sh_vol, a_sh["mask"]),
             gt_preservation="fail", gt_usable=False, note="Label volume changed: 500ML -> 250ML.")

    cf_dup, _ = _draw_product("#6b4226", "#f0d9a8", ("RIVER", "COFFFE", "DARK ROAST"), "pouch")
    add_case("FAIL-LABEL-CORRUPT-coffee", "coffee", "label_text_corrupted",
             _place(cf_dup, base_assets["coffee"]["mask"]),
             gt_preservation="fail", gt_usable=False, note="Corrupted label word: COFFEE -> COFFFE.")

    # (d) Accuracy: add_text errors
    add_case("FAIL-ADDTEXT-MISSING-tea", "tea", "add_text_missing",
             _place(base_assets["tea"]["photo"], base_assets["tea"]["mask"], shift=(0, 35)),
             gt_preservation="pass", gt_usable=False, add_text="SALE", gt_add_text="fail",
             note="Requested added text 'SALE' omitted completely.")
    add_case("FAIL-ADDTEXT-TYPO-tea", "tea", "add_text_misspelled",
             _draw_top_text(_place(base_assets["tea"]["photo"], base_assets["tea"]["mask"], shift=(0, 35)), "SAEL"),
             gt_preservation="pass", gt_usable=False, add_text="SALE", gt_add_text="fail",
             note="Requested added text 'SALE' misspelled as 'SAEL'.")
    add_case("FAIL-ADDTEXT-PARTIAL-tea", "tea", "add_text_partial",
             _draw_top_text(_place(base_assets["tea"]["photo"], base_assets["tea"]["mask"], shift=(0, 35)), "BIG"),
             gt_preservation="pass", gt_usable=False, add_text="BIG SALE", gt_add_text="fail",
             note="Requested 'BIG SALE', only 'BIG' rendered.")

    # Save labels.jsonl
    labels_path = DATASET_DIR / "labels.jsonl"
    labels_path.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")

    # --- 2. Standalone OCR evaluation on clean product photos ---
    ocr_rows = []
    tot_chars = tot_char_err = tot_words = tot_word_err = exact_matches = 0
    for pid, a in base_assets.items():
        lines = read_lines(a["photo"])
        hyp_text = " ".join(lines).casefold().strip()
        ref_text = a["label_text"].casefold().strip()
        ref_words = words(ref_text)
        hyp_words = words(hyp_text)
        c_err = _edit_distance(list(ref_text), list(hyp_text))
        w_err = _edit_distance(ref_words, hyp_words)
        found = found_words(lines, ref_words)
        is_exact = (found == set(ref_words))
        exact_matches += int(is_exact)
        tot_chars += len(ref_text)
        tot_char_err += c_err
        tot_words += len(ref_words)
        tot_word_err += w_err
        ocr_rows.append({
            "product_id": pid,
            "ref_text": a["label_text"],
            "ocr_lines": lines,
            "found_all_words": is_exact,
            "cer": round(c_err / max(1, len(ref_text)), 4),
            "wer": round(w_err / max(1, len(ref_words)), 4),
        })

    ocr_summary = {
        "evaluated_products": len(ocr_rows),
        "exact_word_match_rate": round(exact_matches / max(1, len(ocr_rows)), 4),
        "cer": round(tot_char_err / max(1, tot_chars), 4),
        "wer": round(tot_word_err / max(1, tot_words), 4),
        "per_product": ocr_rows,
    }

    # --- 3. Evaluate preservation, add_text accuracy, and verdict aggregation ---
    pres_counts = Counter()  # tp/fp/tn/fn/unlocatable
    addtext_counts = Counter()
    verdict_counts = Counter()
    case_results = []

    for c in cases:
        a = base_assets[c["product_id"]]
        out_img = np.array(Image.open(c["output_path"]).convert("RGB"))
        pres = check_preservation(a["photo"], a["mask"], out_img, a["label_words"])

        # Preservation metrics (positive = damaged/fail)
        if c["gt_preservation"] == "fail":
            if pres.status == "fail":
                pres_counts["tp"] += 1
            else:
                pres_counts["fn"] += 1
        elif c["gt_preservation"] == "pass":
            if pres.status == "fail":
                pres_counts["fp"] += 1
            elif pres.status == "pass":
                pres_counts["tn"] += 1
            else:
                pres_counts["unlocatable_on_valid"] += 1
        elif c["gt_preservation"] == "unlocatable":
            pres_counts["expected_unlocatable_returned_none" if pres.status is None else "expected_unlocatable_other"] += 1

        # Accuracy (add_text only; YOLOX detector not present locally)
        acc_res = Accuracy()
        if c["add_text"]:
            item = ImageItem(
                item_id=c["case_id"], product_id=c["product_id"],
                photo=DATASET_DIR / "photos" / f"{c['product_id']}.png",
                mask=DATASET_DIR / "masks" / f"{c['product_id']}.png",
                product=a["desc"], label_text=a["label_text"],
                request=f'Add "{c["add_text"]}"', asks=["Is it on a table?"],
                add_text=c["add_text"],
            )
            acc_res = check_accuracy(item, out_img, detector=None, product_centre=pres.centre)
            status_at = acc_res.demands[0].status if acc_res.demands else None
            if c["gt_add_text"] == "fail":
                addtext_counts["tp" if status_at == "fail" else "fn"] += 1
            else:
                addtext_counts["fp" if status_at == "fail" else "tn"] += 1

        # Verdict aggregation test with controlled oracle-like stub judge
        # (Explicitly NOT live AI-judge accuracy!)
        stub_answers = {
            "product_same": {"answer": "no" if c["gt_preservation"] != "pass" else "yes", "why": "stub"},
            "label_same": {"answer": "no" if "label" in c["failure_type"] or c["failure_type"] == "smear_label" else "yes", "why": "stub"},
            "instruction_0": {"answer": "yes", "why": "stub"},
            "defect_0": {"answer": "no", "why": "stub"},
            "defect_1": {"answer": "no", "why": "stub"},
            "defect_2": {"answer": "no", "why": "stub"},
            "defect_3": {"answer": "no", "why": "stub"},
            "defect_4": {"answer": "no", "why": "stub"},
        }
        if c["add_text"]:
            stub_answers["add_text"] = {"answer": "yes" if c["gt_add_text"] == "pass" else "no", "why": "stub"}

        combined = judge_output(pres, acc_res, stub_answers)
        is_usable = usable(combined)
        gt_bad = not c["gt_usable"]
        pred_bad = (is_usable is False)
        if gt_bad and pred_bad:
            verdict_counts["tp"] += 1
        elif gt_bad and not pred_bad:
            verdict_counts["fn"] += 1
        elif not gt_bad and pred_bad:
            verdict_counts["fp"] += 1
        else:
            verdict_counts["tn"] += 1

        case_results.append({
            "case_id": c["case_id"],
            "product_id": c["product_id"],
            "failure_type": c["failure_type"],
            "gt_preservation": c["gt_preservation"],
            "gt_usable": c["gt_usable"],
            "pres_status": pres.status,
            "pres_reasons": pres.reasons,
            "pres_measures": pres.measures,
            "add_text_status": acc_res.demands[0].status if acc_res.demands else None,
            "add_text_reason": acc_res.demands[0].reason if acc_res.demands else "",
            "combined_usable_with_stub_judge": is_usable,
            "note": c["note"],
        })

    report = {
        "dataset_dir": str(DATASET_DIR),
        "total_cases": len(cases),
        "valid_cases": sum(1 for c in cases if c["gt_usable"]),
        "damaged_or_incorrect_cases": sum(1 for c in cases if not c["gt_usable"]),
        "ocr_clean_labels": ocr_summary,
        "code_preservation_metrics": _metrics(
            pres_counts["tp"], pres_counts["fp"], pres_counts["tn"], pres_counts["fn"]
        ),
        "code_preservation_extra": {
            "unlocatable_on_valid": pres_counts["unlocatable_on_valid"],
            "expected_unlocatable_returned_none": pres_counts["expected_unlocatable_returned_none"],
            "expected_unlocatable_other": pres_counts["expected_unlocatable_other"],
        },
        "add_text_accuracy_metrics": _metrics(
            addtext_counts["tp"], addtext_counts["fp"], addtext_counts["tn"], addtext_counts["fn"]
        ),
        "verdict_aggregation_with_stub_judge_metrics": _metrics(
            verdict_counts["tp"], verdict_counts["fp"], verdict_counts["tn"], verdict_counts["fn"]
        ),
        "object_counting_status": "not_evaluated (YOLOX model file not present locally; no uncontrolled download performed)",
        "live_ai_judge_status": "not_evaluated (no live API credentials configured)",
        "cases": case_results,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    r = build_and_evaluate()
    print(f"Image eval complete: {r['total_cases']} cases ({r['valid_cases']} valid, {r['damaged_or_incorrect_cases']} damaged/incorrect)")
    print("\n--- OCR (clean product labels, RapidOCR CPU) ---")
    o = r["ocr_clean_labels"]
    print(f"  exact_word_match_rate: {o['exact_word_match_rate']} | CER: {o['cer']} | WER: {o['wer']}")
    for row in o["per_product"]:
        print(f"  {row['product_id']:8s}: found_all={row['found_all_words']} cer={row['cer']} wer={row['wer']} lines={row['ocr_lines']}")
    print("\n--- Code-based preservation (positive = damaged) ---")
    print(" ", r["code_preservation_metrics"])
    print("  extra:", r["code_preservation_extra"])
    print("\n--- add_text OCR accuracy (positive = incorrect/missing) ---")
    print(" ", r["add_text_accuracy_metrics"])
    print("\n--- Verdict aggregation with STUB judge (logic only, NOT AI judge accuracy) ---")
    print(" ", r["verdict_aggregation_with_stub_judge_metrics"])
    print("\n--- Non-pass / mismatch details ---")
    for c in r["cases"]:
        mismatch = (c["gt_preservation"] in ("pass", "fail") and c["pres_status"] != c["gt_preservation"]) or (
            c["gt_add_text"] is not None if "gt_add_text" in c else False
        )
        if c["pres_status"] != c["gt_preservation"] or (c["add_text_status"] is not None and (c["add_text_status"] == "fail") == c["gt_usable"]):
            print(f"  {c['case_id']:28s} gt_pres={c['gt_preservation']:11s} got={str(c['pres_status']):6s} add_text={c['add_text_status']} reasons={c['pres_reasons']}")
    print(f"\nSaved full results to {OUT_JSON}")


if __name__ == "__main__":
    main()

"""Test one image-editing model on the product photo pack.

    python -m twisttest.image.run_all --pack data/image/items.jsonl
        --provider gemini --model gemini-nano-banana-3 --key-env GEMINI_API_KEY
        --judge-address URL --judge-model NAME --judge-key-env JUDGE_KEY
        --price-per-image 0.0336 --run-id nano-3

Add --plan-only to see the number of calls and the price without calling anything.
Starting the same --run-id again continues it; finished calls are never paid for twice.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from openai import OpenAIError

from twisttest.analysis.io import read_json
from twisttest.checks.solver import same_model
from twisttest.image import ocr
from twisttest.image.accuracy import check_accuracy, detector_knows
from twisttest.image.adapters import MAX_SIDES, PROVIDERS, SetupError, edit
from twisttest.image.detector import MODEL as DETECTOR_FILE
from twisttest.image.detector import Detector
from twisttest.image.fairness import check_variant, readable_words
from twisttest.image.items import MAX_SIDE, from_bytes, load_mask, load_pack, load_photo, pack_hash, png_bytes, write_jsonl
from twisttest.image.judge import Judge
from twisttest.image.preserve import LIMITS, check_preservation
from twisttest.image.report import headline, write_report
from twisttest.image.review import write_review
from twisttest.image.runner import Job, run_jobs
from twisttest.image.twists import TWISTS, Product, make_variant, parse_twists
from twisttest.image.verdict import judge_output, usable
from twisttest.run_all import make_run_id, sha256, valid_run_id

# Pictures checked at once. Each uses about two CPU threads, so this leaves some free.
CHECK_WORKERS = max(1, min(4, (os.cpu_count() or 2) // 3))


class Stopped(RuntimeError):
    """The run cannot continue; the message says what to do."""


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pack", type=Path, default=Path("data/image/items.jsonl"))
    parser.add_argument("--max-products", type=int, help="use only the first N products (for a pilot)")
    parser.add_argument("--provider", choices=PROVIDERS, required=True)
    parser.add_argument("--address", help="base URL (default: the provider's own)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--key-env", required=True, metavar="NAME", help="environment variable holding the API key")
    parser.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                        help="extra setting for the model, such as quality=high; repeatable")
    parser.add_argument("--judge-address", required=True, help="OpenAI-compatible chat address that accepts pictures")
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--judge-key-env", required=True, metavar="NAME")
    parser.add_argument("--twists", nargs="+", default=list(TWISTS), metavar="NAME[:STRENGTH]",
                        help="harder versions (default: " + " ".join(TWISTS) + ")")
    parser.add_argument("--max-side", type=int, metavar="PIXELS",
                        help="longest side of the photos (default: 1024, or 504 for cloudflare)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean-runs", type=int, default=2, help="how often each clean request is asked")
    parser.add_argument("--workers", type=int, default=4, help="pictures requested at the same time")
    parser.add_argument("--price-per-image", type=float)
    parser.add_argument("--claims", type=Path, help='JSON list of {"metric", "value", "source"}')
    parser.add_argument("--run-id")
    parser.add_argument("--out-root", type=Path, default=Path("runs/image"))
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    if args.clean_runs < 1 or args.workers < 1:
        parser.error("--clean-runs and --workers must be at least 1")
    if args.max_products is not None and args.max_products < 1:
        parser.error("--max-products must be at least 1")
    if args.price_per_image is not None and args.price_per_image < 0:
        parser.error("--price-per-image cannot be negative")
    if args.run_id is not None and not valid_run_id(args.run_id):
        parser.error("--run-id may use only letters, digits, '.', '_' and '-', and not start with '.'")
    if same_model(args.model, args.judge_model):
        parser.error("the judge must be a different model from the one being tested")
    if any("=" not in pair for pair in args.param):
        parser.error("--param needs NAME=VALUE")
    args.param = dict(pair.split("=", 1) for pair in args.param)
    if args.provider == "cloudflare" and not args.address:
        account = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
        if not account.isalnum():
            parser.error("set the environment variable CLOUDFLARE_ACCOUNT_ID to your account id")
        args.address = PROVIDERS["cloudflare"].format(account=account)
    args.address = (args.address or PROVIDERS[args.provider]).rstrip("/")
    most = MAX_SIDES.get(args.provider, MAX_SIDE)
    args.max_side = args.max_side or most
    if not 256 <= args.max_side <= most:
        parser.error(f"--max-side must be from 256 to {most} for {args.provider}")
    try:
        args.twist_pairs = parse_twists(args.twists)
        args.claim_rows = read_claims(args.claims)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return args


def read_claims(path: Path | None) -> list[dict]:
    if path is None:
        return []
    rows = read_json(path)
    good = isinstance(rows, list) and all(
        isinstance(r, dict) and isinstance(r.get("metric"), str) and type(r.get("value")) in (int, float)
        and 0 <= r["value"] <= 1 for r in rows)
    if not good:
        raise ValueError(f'{path}: expected a list of {{"metric": text, "value": 0 to 1, "source": text}}')
    return rows


def vendor(address: str) -> str:
    """The provider's domain, such as googleapis.com."""
    return ".".join((urlsplit(address).hostname or "").split(".")[-2:])


def prepare(run_dir: Path, items: list, args: argparse.Namespace):
    """Write the photos and harder versions. Returns (products, clean label words, jobs)."""
    products, clean_words = {}, {}
    for item in items:
        if item.product_id not in products:
            photo = load_photo(item.photo, args.max_side)
            mask = load_mask(item.mask, photo.shape)
            if not 0.01 < mask.mean() < 0.95:
                raise Stopped(f"{item.mask}: the outline covers {mask.mean():.0%} of the photo. It must be "
                              "white on the product and black elsewhere.")
            products[item.product_id] = Product(item.product_id, photo, mask, item.product_class)
            clean_words[item.product_id] = readable_words(photo, mask, item.label_text)
            path = run_dir / "photos" / f"{item.product_id}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(png_bytes(photo))

    jobs = [Job(f"{item.item_id}__run{run}", item.item_id, None, "original", run, item.request,
                png_bytes(products[item.product_id].photo))
            for item in items for run in range(1, args.clean_runs + 1)]
    rows, impossible = [], 0
    (run_dir / "variants").mkdir(exist_ok=True)
    for item in items:
        for name, strength in args.twist_pairs:
            made = make_variant(item, products, name, strength, args.seed)
            if made is None:
                impossible += 1
                continue
            row, photo = made
            status, note = check_variant(item, products[item.product_id], row, photo, clean_words[item.product_id])
            data = png_bytes(photo)
            path = run_dir / "variants" / f"{row['variant_id']}.png"
            path.write_bytes(data)
            rows.append({**row, "photo": f"variants/{path.name}", "validator_status": status, "validator_notes": note})
            if status == "passed":
                jobs.append(Job(f"{row['variant_id']}__run1", item.item_id, row["variant_id"], "twisted", 1,
                                row["request"], data))
    write_jsonl(run_dir / "items.jsonl", [item.as_row() for item in items])
    write_jsonl(run_dir / "validated.jsonl", rows)
    rejected = sum(row["validator_status"] == "rejected" for row in rows)
    print(f"Harder versions: {len(rows) - rejected} fair, {rejected} rejected as unfair, {impossible} not possible")
    return products, clean_words, jobs


def check_outputs(run_dir: Path, items: list, products: dict, clean_words: dict, generations: list[dict],
                  judge: Judge, detector, model: str) -> list[dict]:
    by_id = {item.item_id: item for item in items}

    def check(made: dict) -> dict:
        checks = correct = None
        measures: dict = {}
        if made["status"] == "ok":
            item = by_id[made["item_id"]]
            product = products[item.product_id]
            output = from_bytes((run_dir / made["output"]).read_bytes())
            kept = check_preservation(product.photo, product.mask, output, clean_words[item.product_id])
            exact = check_accuracy(item, output, detector, kept.centre)
            checks = judge_output(kept, exact, judge.look(item, product.photo, output))
            correct, measures = usable(checks), kept.measures
            failure = {True: None, False: "failed_check", None: "needs_review"}[correct]
        elif made["status"] == "no_picture":
            correct, failure = False, "no_picture"
        else:
            failure = "call_failed"
        return {
            "record_id": made["record_id"], "item_id": made["item_id"], "variant_id": made["variant_id"],
            "kind": made["kind"], "model": model, "run": made["run"], "output": made["output"],
            "correct": correct, "failure_type": failure, "note": made["note"], "checks": checks,
            "measures": measures,
        }

    records = []
    with ThreadPoolExecutor(max_workers=CHECK_WORKERS) as pool:
        futures = [pool.submit(check, made) for made in generations]
        try:
            for number, future in enumerate(futures, start=1):  # in order, whatever finishes first
                record = future.result()
                records.append(record)
                print(f"{number}/{len(futures)} {record['record_id']}: {record['failure_type'] or 'usable'}", flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return records


def write_settings(run_dir: Path, settings: dict) -> None:
    """Remember the settings, or refuse to mix two different tests in one folder."""
    path = run_dir / "settings.json"
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        changed = sorted(name for name in settings if old.get(name) != settings[name])
        if changed:
            raise Stopped(f"{run_dir} was started with different settings ({', '.join(changed)}). Use another --run-id.")
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise Stopped(f"{run_dir} already holds something else. Use another --run-id.")
    run_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> Path | None:
    items = load_pack(args.pack, args.max_products)
    most = len(items) * (args.clean_runs + len(args.twist_pairs))
    price = "price not given" if args.price_per_image is None else f"at most ${most * args.price_per_image:.2f}"
    print(f"{len(items)} requests: up to {most} pictures ({price}) and about {most} judge calls (not in that price).")
    if args.plan_only:
        return None

    keys = {}
    for name in (args.key_env, args.judge_key_env):
        if not os.environ.get(name):
            raise Stopped(f"environment variable {name} is not set")
        keys[name] = os.environ[name]
    names = {name for item in items for name in item.counts}
    unknown = sorted(name for name in names if not detector_knows(name))
    if unknown:
        raise Stopped(f"these objects cannot be counted: {', '.join(unknown)}")
    if names and not DETECTOR_FILE.is_file():
        raise Stopped("the object counter is missing. Run: python -m twisttest.image.detector --download")

    run_id = args.run_id or make_run_id(args.model, args.seed)
    run_dir, cache = args.out_root / run_id, args.out_root / "cache"
    model_settings = {"provider": args.provider, "address": args.address, "model": args.model, "params": args.param}
    settings = {
        **model_settings, "pack_sha256": pack_hash(items), "max_side": args.max_side, "seed": args.seed,
        "twists": [f"{name}:{strength}" for name, strength in args.twist_pairs],
        "clean_runs": args.clean_runs, "judge_address": args.judge_address, "judge_model": args.judge_model,
        "limits": LIMITS,
    }
    write_settings(run_dir, settings)
    print(f"Run {run_id} -> {run_dir}")
    ocr.use_cache(cache / "ocr")

    products, clean_words, jobs = prepare(run_dir, items, args)
    print("\n=== make pictures", flush=True)
    key = keys[args.key_env]
    generations = run_jobs(
        jobs, model_settings, cache / "pictures", run_dir / "outputs",
        lambda job: edit(args.provider, args.address, args.model, job.request, job.photo, key, args.param),
        args.workers, lambda line: print(line.replace(key, "***"), flush=True))
    for row in generations:
        row["note"] = row["note"].replace(key, "***")
    write_jsonl(run_dir / "generations.jsonl", generations)
    failed = [row for row in generations if row["status"] == "call_failed"]
    if len(failed) > 0.2 * len(generations):
        raise Stopped(f"{len(failed)} of {len(generations)} calls failed, first: {failed[0]['note']}. "
                      "Nothing was judged. Fix the cause and start the same --run-id again.")

    print("\n=== check pictures", flush=True)
    started = time.perf_counter()
    judge = Judge(args.judge_address, args.judge_model, keys[args.judge_key_env], cache / "judge")
    records = check_outputs(run_dir, items, products, clean_words, generations, judge,
                            Detector() if names else None, args.model)
    write_jsonl(run_dir / "records.jsonl", records)
    print(f"checked {len(records)} outputs in {time.perf_counter() - started:.0f}s")

    files = ("items.jsonl", "validated.jsonl", "generations.jsonl", "records.jsonl")
    manifest = {
        "run_id": run_id, "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"), **settings,
        "price_per_image": args.price_per_image, "claims": args.claim_rows,
        "is_sample": (args.pack.parent / "SAMPLE.txt").is_file(),
        "same_vendor_judge": vendor(args.address) == vendor(args.judge_address),
        "files": {name: sha256(run_dir / name) for name in files},
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report = write_report(run_dir)
    write_review(run_dir, seed=args.seed)
    print(f"\n{headline(report)}\nReport: {run_dir / 'report.html'}\nRating page: {run_dir / 'review.html'}")
    return run_dir


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run(args)
    except (Stopped, SetupError, OpenAIError, OSError, ValueError) as error:
        text = str(error)
        for name in (args.key_env, args.judge_key_env):
            text = text.replace(os.environ.get(name) or "\0", "***")
        print(f"Stopped: {text}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

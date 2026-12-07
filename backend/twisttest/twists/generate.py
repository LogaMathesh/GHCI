"""Write data/variants.jsonl from data/items.jsonl. Never calls a model."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .base import Item, Twist, Variant
from .llm import DEFAULT_REPLIES
from .registry import REGISTRY, build_registry

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ITEMS = ROOT / "data" / "items.jsonl"
DEFAULT_OUT = ROOT / "data" / "variants.jsonl"


def read_items(path: Path) -> list[Item]:
    """Read items.jsonl in the shared contract format."""
    items: list[Item] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            where = f"{path}:{number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{where}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{where}: expected a JSON object")
            if "item_id" not in row and "id" in row:
                raise ValueError(
                    f"{where}: has `id`, not the contract's `item_id`. This is Module 1's "
                    "current format; convert it with `python -m twisttest.bridge items`"
                )
            fields = ("item_id", "benchmark", "question", "answer")
            if not all(isinstance(row.get(f), str) and row[f].strip() for f in fields):
                raise ValueError(f"{where}: need non-empty strings {', '.join(fields)}")
            item_id = row["item_id"]
            if item_id in seen:
                raise ValueError(f"{where}: duplicate item_id {item_id}")
            seen.add(item_id)
            items.append(Item(*(row[f] for f in fields)))
    return items


def parse_specs(specs: list[str],
                registry: dict[str, Twist] = REGISTRY) -> list[tuple[str, float]]:
    """Turn `typos:0.05,0.10` style arguments into (name, strength) pairs."""
    pairs: list[tuple[str, float]] = []
    for spec in specs:
        name, separator, values = spec.partition(":")
        if name not in registry:
            raise ValueError(f"Unknown twist {name!r}; choose from {', '.join(registry)}")
        twist = registry[name]
        strengths = (
            [float(v) for v in values.split(",")] if separator
            else [getattr(twist, "default_strength", 1.0)]
        )
        for strength in strengths:
            if hasattr(twist, "check_strength"):
                twist.check_strength(strength)
            if (name, strength) in pairs:
                raise ValueError(f"{name} at strength {strength} was requested twice")
            pairs.append((name, strength))
    return pairs


def generate(items: list[Item], pairs: list[tuple[str, float]], seed: int,
             registry: dict[str, Twist] = REGISTRY) -> tuple[list[Variant], dict[tuple[str, float], int]]:
    """Apply every (twist, strength) to every item; count the skips for each."""
    variants: list[Variant] = []
    skipped = {pair: 0 for pair in pairs}
    for item in items:
        for name, strength in pairs:
            variant = registry[name].apply(item, strength, seed)
            if variant is None:
                skipped[(name, strength)] += 1
            else:
                variants.append(variant)
    return variants, skipped


def write_variants(path: Path, variants: list[Variant]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for variant in variants:
            stream.write(json.dumps(asdict(variant), ensure_ascii=False) + "\n")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    parser.add_argument("--twist", action="append", required=True, metavar="NAME[:S1,S2]",
                        help="repeatable; names: " + ", ".join(REGISTRY))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--replies", type=Path, default=DEFAULT_REPLIES,
                        help="saved model replies used by the llm_ twists")
    args = parser.parse_args(argv)
    try:
        registry = build_registry(args.replies)
        pairs = parse_specs(args.twist, registry)
        items = read_items(args.items)
        variants, skipped = generate(items, pairs, args.seed, registry)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    write_variants(args.out, variants)
    print(f"{len(items)} items, seed {args.seed}")
    print(f"{'twist':<18}{'strength':>9}{'written':>9}{'skipped':>9}")
    for name, strength in pairs:
        count = skipped[(name, strength)]
        print(f"{name:<18}{strength:>9}{len(items) - count:>9}{count:>9}")
        if count and hasattr(registry[name], "why_skipped"):
            reasons = Counter(filter(None, (registry[name].why_skipped(i) for i in items)))
            print("    skipped because: " + ", ".join(f"{r} {n}" for r, n in reasons.items()))
    print(f"Wrote {len(variants)} variants to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

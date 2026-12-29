"""Export a reproducible subset of GSM8K's main test split as JSONL."""
import argparse
import json
import re
from pathlib import Path
from typing import Iterable, Mapping

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "data" / "items.jsonl"
LOCAL_TEST_PARQUET = ROOT / "data" / "test.parquet"
BENCHMARK = "gsm8k"
REMOTE_TEST_PARQUET = (
    "https://huggingface.co/datasets/openai/gsm8k/resolve/main/"
    "main/test-00000-of-00001.parquet"
)
GSM8K_ANSWER = re.compile(
    r"####\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
)


def answer_number(raw_answer: str) -> str:
    """Return the numeric target following GSM8K's final-answer marker."""
    match = GSM8K_ANSWER.search(raw_answer)
    if match is None:
        raise ValueError("GSM8K answer does not contain a numeric #### target")
    return match.group(1).replace(",", "")


def build_items(rows: Iterable[Mapping[str, str]], limit: int = 50) -> list[dict[str, str]]:
    if limit < 0:
        raise ValueError("limit must be zero or greater")

    items = []
    for index, row in enumerate(rows):
        if index >= limit:
            break
        items.append({
            "item_id": f"gsm8k-test-{index}",
            "benchmark": BENCHMARK,
            "question": row["question"],
            "answer": answer_number(row["answer"]),
        })
    return items


def write_items(output: Path = DEFAULT_OUTPUT, limit: int = 50) -> int:
    test_file = str(LOCAL_TEST_PARQUET) if LOCAL_TEST_PARQUET.is_file() else REMOTE_TEST_PARQUET
    dataset = load_dataset("parquet", data_files={"test": test_file}, split="test")
    items = build_items(dataset, limit)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as file:
        for item in items:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")
    return len(items)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=50, help="Number of test questions to write")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    count = write_items(args.out, args.limit)
    print(f"Wrote {count} items to {args.out}")


if __name__ == "__main__":
    main()

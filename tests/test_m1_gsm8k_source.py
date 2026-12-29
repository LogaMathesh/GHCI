"""Module 1: the GSM8K loader writes contract items.jsonl (no network)."""
import json
from pathlib import Path
from unittest.mock import patch

from twisttest.sources.gsm8k import answer_number, write_items


def test_writes_contract_items_without_network(tmp_path: Path) -> None:
    rows = [
        {"question": "first question", "answer": "work #### 1,200"},
        {"question": "second question", "answer": "work #### 2"},
    ]
    output = tmp_path / "items.jsonl"
    with patch("twisttest.sources.gsm8k.load_dataset", return_value=rows) as loader:
        count = write_items(output, limit=1)

    loader.assert_called_once()
    assert loader.call_args.args == ("parquet",)
    assert loader.call_args.kwargs["split"] == "test"
    assert count == 1
    items = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert items == [{
        "item_id": "gsm8k-test-0",
        "benchmark": "gsm8k",
        "question": "first question",
        "answer": "1200",
    }]


def test_answer_number_strips_commas() -> None:
    assert answer_number("so 3 + 4 = 7\n#### 1,234") == "1234"


def test_shipped_items_file_follows_contract() -> None:
    path = Path(__file__).resolve().parents[1] / "data" / "items.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 50
    for index, row in enumerate(rows):
        assert set(row) == {"item_id", "benchmark", "question", "answer"}
        assert row["item_id"] == f"gsm8k-test-{index}"
        assert row["benchmark"] == "gsm8k"
        assert isinstance(row["answer"], str) and "," not in row["answer"]

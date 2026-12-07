import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from twisttest.sources.gsm8k import write_items


class Gsm8kSourceTests(unittest.TestCase):
    def test_writes_normalized_limited_items_without_network(self) -> None:
        rows = [
            {"question": "first question", "answer": "work #### 1,200"},
            {"question": "second question", "answer": "work #### 2"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "items.jsonl"
            with patch("twisttest.sources.gsm8k.load_dataset", return_value=rows) as loader:
                count = write_items(output, limit=1)

            loader.assert_called_once()
            self.assertEqual(loader.call_args.args, ("parquet",))
            self.assertEqual(loader.call_args.kwargs["split"], "test")
            self.assertEqual(count, 1)
            items = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(items, [{
                "id": "gsm8k-test-0",
                "question": "first question",
                "answer": "1200",
            }])


if __name__ == "__main__":
    unittest.main()

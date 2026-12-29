import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import app.main as api


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.items_path = self.root / "items.jsonl"
        self.items_path.write_text(
            json.dumps({
                "id": "gsm8k-test-0",
                "question": "What is 1 + 1?",
                "answer": "2",
            }) + "\n",
            encoding="utf-8",
        )
        self.items_patch = patch.object(api, "ITEMS_FILE", self.items_path)
        self.runs_patch = patch.object(api, "RUNS_DIR", self.root / "runs")
        self.items_patch.start()
        self.runs_patch.start()
        self.addCleanup(self.items_patch.stop)
        self.addCleanup(self.runs_patch.stop)
        self.addCleanup(self.temporary_directory.cleanup)
        self.client = TestClient(api.app)

    def test_health_and_item_endpoints(self) -> None:
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["items_available"], 1)

        page = self.client.get("/items", params={"offset": 0, "limit": 1})
        self.assertEqual(page.status_code, 200)
        self.assertEqual(page.json()["items"][0]["id"], "gsm8k-test-0")
        self.assertEqual(self.client.get("/items/gsm8k-test-0").status_code, 200)
        self.assertEqual(self.client.get("/items/missing").status_code, 404)

    def test_background_run_status_and_records(self) -> None:
        def fake_runner(arguments: list[str]) -> int:
            output_path = Path(arguments[arguments.index("--out") + 1])
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps({
                    "id": "gsm8k-test-0",
                    "item_id": "gsm8k-test-0",
                    "kind": "original",
                    "run": 1,
                    "correct": True,
                }) + "\n",
                encoding="utf-8",
            )
            return 0

        with patch.object(api, "run_main", side_effect=fake_runner):
            created = self.client.post("/runs", json={"runs": 1})
            self.assertEqual(created.status_code, 202)
            run_id = created.json()["id"]

            for _ in range(100):
                current = self.client.get(f"/runs/{run_id}")
                if current.json()["status"] in ("completed", "failed"):
                    break
                time.sleep(0.01)

            self.assertEqual(current.status_code, 200)
            self.assertEqual(current.json()["status"], "completed")
            self.assertEqual(current.json()["completed_records"], 1)
            records = self.client.get(f"/runs/{run_id}/records")
            self.assertEqual(records.status_code, 200)
            self.assertEqual(records.json()["records"][0]["correct"], True)

        self.assertEqual(self.client.get("/runs/missing").status_code, 404)


if __name__ == "__main__":
    unittest.main()

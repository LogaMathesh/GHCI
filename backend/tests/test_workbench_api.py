import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from PIL import Image

import app.main as api
import app.workbench as workbench


def png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (24, 16), color=(30, 150, 80)).save(buffer, format="PNG")
    return buffer.getvalue()


class WorkbenchApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.runs_patch = patch.object(workbench, "RUNS_DIR", self.root / "runs")
        self.runs_patch.start()
        self.addCleanup(self.temporary_directory.cleanup)
        self.client = TestClient(api.app)
        self.addCleanup(self.runs_patch.stop)
        self.addCleanup(self.client.close)

    def _import_image_dataset(self) -> tuple[str, str]:
        uploaded = self.client.post(
            "/app/assets",
            params={"filename": "leaf.png"},
            content=png_bytes(),
            headers={"Content-Type": "image/png"},
        )
        self.assertEqual(uploaded.status_code, 201, uploaded.text)
        asset_id = uploaded.json()["id"]
        dataset = self.client.post(
            "/app/datasets/import",
            params={"name": "Leaf images", "modality": "image"},
            content=json.dumps([{
                "item_id": "leaf-1",
                "question": "What color is the leaf?",
                "answer": "green",
                "image": "leaf.png",
            }]),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(dataset.status_code, 201, dataset.text)
        self.assertEqual(dataset.json()["items"][0]["image_asset_id"], asset_id)
        return dataset.json()["id"], asset_id

    def _wait_for_run(self, run_id: str) -> dict:
        current = {}
        for _ in range(200):
            response = self.client.get(f"/app/runs/{run_id}")
            self.assertEqual(response.status_code, 200)
            current = response.json()
            if current["status"] in {"completed", "failed"}:
                return current
            time.sleep(0.01)
        self.fail(f"Run did not finish: {current}")

    def test_numeric_scoring_does_not_round_large_values(self) -> None:
        self.assertFalse(
            workbench._score("9007199254740992", "9007199254740993", "numeric")
        )

    def test_image_run_emits_stage_events_and_never_persists_key(self) -> None:
        dataset_id, asset_id = self._import_image_dataset()
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="green"))]
        )
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = completion
        with patch.object(workbench, "OpenAI", return_value=mock_client):
            created = self.client.post(
                "/app/runs",
                json={
                    "dataset_id": dataset_id,
                    "address": "http://127.0.0.1:8080/v1",
                    "model": "vision-local",
                    "api_key": "private-test-key",
                    "runs": 1,
                    "image_transform": "grayscale",
                },
            )
            self.assertEqual(created.status_code, 202, created.text)
            run_id = created.json()["id"]
            finished = self._wait_for_run(run_id)

        self.assertEqual(finished["status"], "completed")
        self.assertEqual(finished["summary"]["accuracy"], 1)
        calls = mock_client.chat.completions.create.call_args_list
        self.assertEqual(len(calls), 2)
        message = calls[0].kwargs["messages"][0]["content"]
        self.assertEqual(message[0]["type"], "text")
        self.assertTrue(message[1]["image_url"]["url"].startswith("data:image/png;base64,"))

        events = self.client.get(f"/app/runs/{run_id}/events").json()
        self.assertEqual(
            [event["stage"] for event in events if event["type"] == "stage.started"],
            ["prepare", "validate", "inference", "scoring"],
        )
        records = self.client.get(f"/app/runs/{run_id}/records").json()["records"]
        self.assertEqual(records[0]["image_asset_id"], asset_id)
        self.assertEqual([record["input_variant"] for record in records], ["original", "grayscale"])
        self.assertEqual(records[1]["image_transform"], "grayscale")
        processed = self.client.get(records[0]["processed_image_url"])
        self.assertEqual(processed.status_code, 200)
        self.assertEqual(processed.headers["content-type"], "image/png")

        run_directory = workbench.RUNS_DIR / run_id
        self.assertNotIn("private-test-key", (run_directory / "run_manifest.json").read_text())
        database = (workbench.RUNS_DIR / "workbench.sqlite3").read_bytes()
        self.assertNotIn(b"private-test-key", database)

    def test_text_run_and_dataset_validation(self) -> None:
        invalid = self.client.post(
            "/app/datasets/import",
            params={"modality": "text"},
            content='{"item_id":"bad","question":"Question only"}',
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(invalid.status_code, 422)

        imported = self.client.post(
            "/app/datasets/import",
            params={"name": "Numbers", "modality": "text"},
            content='{"item_id":"q-1","question":"1 + 1?","answer":"2"}\n',
            headers={"Content-Type": "application/x-ndjson"},
        )
        self.assertEqual(imported.status_code, 201, imported.text)
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Answer: 2"))]
        )
        with patch.object(workbench, "OpenAI", return_value=client):
            created = self.client.post(
                "/app/runs",
                json={
                    "dataset_id": imported.json()["id"],
                    "address": "http://127.0.0.1:8080/v1",
                    "model": "text-local",
                    "api_key": "local",
                },
            )
            self.assertEqual(created.status_code, 202, created.text)
            finished = self._wait_for_run(created.json()["id"])
        self.assertEqual(finished["status"], "completed")
        self.assertEqual(finished["summary"]["correct"], 1)

    def test_text_variations_run_through_the_full_twisttest_pipeline(self) -> None:
        imported = self.client.post(
            "/app/datasets/import",
            params={"name": "Text robustness", "modality": "text"},
            content=json.dumps([{
                "item_id": "q-1",
                "benchmark": "custom",
                "question": "Is the answer yes?",
                "answer": "yes",
            }]),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(imported.status_code, 201, imported.text)

        class CompletedPipeline:
            commands = []

            def __init__(self, command, **_kwargs):
                self.commands.append(command)
                self.command = command
                self.stdout = iter([
                    "=== copy items\n",
                    "=== generate variants (Module 2)\n",
                    "=== validate (Module 3)\n",
                    "=== run originals (Module 1)\n",
                    "1/2: q-1__run1 correct\n",
                    "=== run twisted (Module 1)\n",
                    "1/2: q-1__spacing__1.0__42__run1 correct\n",
                    "=== write run_manifest.json\n",
                    "=== build report (Module 4)\n",
                    "=== check files\n",
                ])
                run_id = command[command.index("--run-id") + 1]
                out_root = Path(command[command.index("--out-root") + 1])
                output = out_root / run_id
                output.mkdir(parents=True)
                variant = {
                    "variant_id": "q-1__spacing__1.0__42",
                    "item_id": "q-1",
                    "question": "Is the answer  yes?",
                    "answer": "yes",
                }
                (output / "variants.jsonl").write_text(json.dumps(variant) + "\n")
                (output / "validated.jsonl").write_text(
                    json.dumps({**variant, "validator_status": "passed"}) + "\n"
                )
                records = [
                    {
                        "record_id": "q-1__run1",
                        "item_id": "q-1",
                        "variant_id": None,
                        "kind": "original",
                        "model": "text-local",
                        "run": 1,
                        "model_output": "Answer: yes",
                        "extracted_answer": "yes",
                        "correct": True,
                    },
                    {
                        "record_id": "q-1__spacing__1.0__42__run1",
                        "item_id": "q-1",
                        "variant_id": variant["variant_id"],
                        "kind": "twisted",
                        "model": "text-local",
                        "run": 1,
                        "model_output": "Answer: yes",
                        "extracted_answer": "yes",
                        "correct": True,
                    },
                ]
                (output / "records.jsonl").write_text(
                    "".join(json.dumps(record) + "\n" for record in records)
                )
                (output / "report.json").write_text(
                    json.dumps({
                        "reproduced": {"accuracy": 1.0},
                        "twists": [{"twist": "spacing", "drop": 0}],
                    })
                )

            def wait(self):
                return 0

        with patch.object(workbench.subprocess, "Popen", CompletedPipeline):
            created = self.client.post(
                "/app/runs",
                json={
                    "dataset_id": imported.json()["id"],
                    "address": "http://127.0.0.1:8080/v1",
                    "model": "text-local",
                    "api_key": "temporary",
                    "runs": 1,
                    "answer_mode": "exact",
                    "text_twists": ["spacing"],
                },
            )
            self.assertEqual(created.status_code, 202, created.text)
            finished = self._wait_for_run(created.json()["id"])

        self.assertEqual(finished["status"], "completed")
        self.assertEqual(finished["total_records"], 2)
        self.assertEqual(finished["summary"]["original_accuracy"], 1.0)
        records = self.client.get(f"/app/runs/{finished['id']}/records").json()["records"]
        self.assertEqual([record["kind"] for record in records], ["original", "twisted"])
        self.assertEqual(records[1]["question"], "Is the answer  yes?")
        stream = self.client.get(f"/app/runs/{finished['id']}/stream?after=0")
        self.assertEqual(stream.headers["content-type"], "text/event-stream; charset=utf-8")
        self.assertIn("event: run.completed", stream.text)
        pipeline_command = CompletedPipeline.commands[0]
        self.assertIn("--answer-mode", pipeline_command)
        self.assertEqual(pipeline_command[pipeline_command.index("--answer-mode") + 1], "exact")

    def test_rejects_invalid_image_and_endpoint_url(self) -> None:
        bad_image = self.client.post(
            "/app/assets",
            content=b"not an image",
            headers={"Content-Type": "image/png"},
        )
        self.assertEqual(bad_image.status_code, 422)
        bad_model = self.client.post(
            "/app/models/test",
            json={
                "address": "http://user:password@example.test/v1",
                "model": "model",
                "api_key": "secret",
            },
        )
        self.assertEqual(bad_model.status_code, 422)

        with patch.object(workbench, "OpenAI") as client:
            client.return_value.models.list.return_value = SimpleNamespace(data=[])
            checked = self.client.post(
                "/app/models/test",
                json={
                    "address": "http://127.0.0.1:8080/v1",
                    "model": "vision-model",
                    "api_key": "temporary",
                    "modality": "image",
                },
            )
        self.assertEqual(checked.status_code, 200)
        self.assertFalse(checked.json()["image_payload_verified"])
        self.assertNotIn("temporary", checked.text)


if __name__ == "__main__":
    unittest.main()

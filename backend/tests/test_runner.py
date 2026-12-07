import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from openai import APITimeoutError

from twisttest.runner.adapter import ask
from twisttest.runner.cache import ReplyCache
from twisttest.runner.run import main


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


class CacheTests(unittest.TestCase):
    def test_cache_hit_and_run_is_part_of_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = ReplyCache(Path(directory))
            call = Mock(side_effect=["first reply", "second run"])

            first = cache.get_or_call("model", "prompt", 0.0, 1, call)
            repeated = cache.get_or_call("model", "prompt", 0.0, 1, call)
            different_run = cache.get_or_call("model", "prompt", 0.0, 2, call)

            self.assertEqual(first, "first reply")
            self.assertEqual(repeated, "first reply")
            self.assertEqual(different_run, "second run")
            self.assertEqual(call.call_count, 2)


class AdapterTests(unittest.TestCase):
    def test_timeout_retries_three_times_with_short_backoff(self) -> None:
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Answer: 2"))]
        )
        with patch("twisttest.runner.adapter.OpenAI") as openai_client, patch(
            "twisttest.runner.adapter.time.sleep"
        ) as sleep:
            create = openai_client.return_value.chat.completions.create
            create.side_effect = [
                APITimeoutError(request=Mock()),
                APITimeoutError(request=Mock()),
                APITimeoutError(request=Mock()),
                response,
            ]
            result = ask("http://localhost:8080/v1", "model", "prompt", "local", 0)

        self.assertEqual(result, "Answer: 2")
        self.assertEqual(create.call_count, 4)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [0.25, 0.5, 1.0])


class RunnerTests(unittest.TestCase):
    def test_resume_does_not_duplicate_or_call_model_again(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = root / "items.jsonl"
            output = root / "records.jsonl"
            cache_dir = root / "cache"
            write_jsonl(items, [{
                "id": "gsm8k-test-0",
                "question": "What is 1 + 1?",
                "answer": "2",
            }])
            arguments = [
                "--items", str(items),
                "--address", "http://127.0.0.1:8080/v1",
                "--model", "local-model",
                "--runs", "1",
                "--out", str(output),
                "--cache-dir", str(cache_dir),
            ]
            response = Mock(return_value="Answer: 2")
            with patch("twisttest.runner.run.ask", response), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(arguments), 0)
            response.assert_called_once()

            second_response = Mock(return_value="Answer: 999")
            with patch(
                "twisttest.runner.run.ask",
                second_response,
            ), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(arguments), 0)
            second_response.assert_not_called()
            records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(records), 1)
            self.assertTrue(records[0]["correct"])

    def test_only_passed_variants_are_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = root / "items.jsonl"
            variants = root / "validated.jsonl"
            output = root / "records.jsonl"
            write_jsonl(items, [{
                "id": "gsm8k-test-0",
                "question": "What is 1 + 1?",
                "answer": "2",
            }])
            write_jsonl(variants, [
                {
                    "id": "variant-0",
                    "item_id": "gsm8k-test-0",
                    "question": "What is two?",
                    "status": "passed",
                },
                {
                    "id": "variant-1",
                    "item_id": "gsm8k-test-0",
                    "question": "What is three?",
                    "status": "failed",
                },
            ])
            arguments = [
                "--items", str(items),
                "--variants", str(variants),
                "--address", "http://127.0.0.1:8080/v1",
                "--model", "local-model",
                "--runs", "1",
                "--out", str(output),
                "--cache-dir", str(root / "cache"),
            ]
            response = Mock(return_value="Answer: 2")
            with patch("twisttest.runner.run.ask", response), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(arguments), 0)

            records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([record["kind"] for record in records], ["original", "twisted"])
            self.assertEqual([record["id"] for record in records], ["gsm8k-test-0", "variant-0"])
            self.assertEqual(response.call_count, 2)

    def test_unreadable_answer_is_counted_separately(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = root / "items.jsonl"
            output = root / "records.jsonl"
            write_jsonl(items, [{
                "id": "gsm8k-test-0",
                "question": "What is 1 + 1?",
                "answer": "2",
            }])
            arguments = [
                "--items", str(items),
                "--address", "http://127.0.0.1:8080/v1",
                "--model", "local-model",
                "--runs", "1",
                "--out", str(output),
                "--cache-dir", str(root / "cache"),
            ]
            response = Mock(return_value="No numeric answer provided.")
            summary_output = io.StringIO()
            with patch("twisttest.runner.run.ask", response), contextlib.redirect_stdout(summary_output):
                self.assertEqual(main(arguments), 0)

            record = json.loads(output.read_text(encoding="utf-8").strip())
            summary_text = summary_output.getvalue()
            summary = json.loads(summary_text[summary_text.index("{"):])
            self.assertIsNone(record["correct"])
            self.assertEqual(summary["wrong"], 0)
            self.assertEqual(summary["unreadable_count"], 1)
            self.assertEqual(summary["score"], "0/0")


if __name__ == "__main__":
    unittest.main()

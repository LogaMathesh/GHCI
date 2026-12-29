"""Image editing, scoring and key handling. Only the stub servers in tools/ are called."""

import importlib.util
import io
import json
import subprocess
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from fastapi.testclient import TestClient
from openai import RateLimitError

import app.image_editing as editing
import app.main as api
import app.workbench as workbench

MODEL_KEY = "sk-image-SECRET-1234567"
JUDGE_KEY = "sk-judge-SECRET-7654321"
TEXT_KEY = "sk-text-SECRET-2468013"


def load_tool(name: str):
    path = workbench.REPO_ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


image_stub = load_tool("stub_image_server")
model_stub = load_tool("stub_model_server")
sample = load_tool("make_sample_products")


@contextmanager
def serve(handler):
    """The stub server, and every (method, path, keys) it was sent."""
    seen = []

    class Recording(handler):
        def _note(self):
            keys = f"{self.headers.get('Authorization')} {self.headers.get('x-goog-api-key')}"
            seen.append((self.command, self.path, keys))

        def do_GET(self):
            self._note()
            super().do_GET()

        def do_POST(self):
            self._note()
            super().do_POST()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Recording)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", seen
    finally:
        server.shutdown()
        server.server_close()


class Base(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        pack = sample.write_pack(self.root / "sample-pack", products=1)
        pack.write_text(pack.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
        for target, name, value in (
            (workbench, "RUNS_DIR", self.root / "runs"),
            (editing, "SAMPLE_PACK", self.root / "sample-pack"),
            (editing, "PACKS_ROOT", self.root / "data-image"),
        ):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(api.app)
        self.addCleanup(self.client.close)

    def form(self, server: str, **changes) -> dict:
        return {
            "provider": "openai", "address": f"{server}/v1", "model": "stub-echo", "api_key": MODEL_KEY,
            "judge_address": f"{server}/v1", "judge_model": "stub-judge", "judge_key": JUDGE_KEY, **changes,
        }

    def wait(self, run_id: str, seconds: float = 180) -> dict:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            run = self.client.get(f"/app/runs/{run_id}").json()
            if run["status"] in {"completed", "failed"}:
                return run
            time.sleep(0.05)
        self.fail(f"Run did not finish: {run}")

    def import_text(self, rows: list[dict]) -> dict:
        reply = self.client.post("/app/datasets/import", params={"modality": "text"}, content=json.dumps(rows))
        self.assertEqual(reply.status_code, 201, reply.text)
        return reply.json()

    def assert_not_on_disk(self, *keys: str) -> None:
        files = [path for path in (self.root / "runs").rglob("*") if path.is_file()]
        self.assertTrue(files)
        for path in files:
            data = path.read_bytes()
            for key in keys:
                self.assertNotIn(key.encode(), data, path)


class ImageEditingTests(Base):
    def test_whole_run_and_no_key_reaches_disk_or_a_command_line(self) -> None:
        commands, printed = [], io.StringIO()
        real = subprocess.Popen

        def recording(command, **options):
            commands.append(command)
            return real(command, **options)

        with serve(image_stub.Handler) as (address, seen), \
                patch.object(editing.subprocess, "Popen", side_effect=recording), \
                self.assertLogs(level="DEBUG") as logs, redirect_stdout(printed), redirect_stderr(printed):
            created = self.client.post(
                "/app/edit/runs", json=self.form(address, pack="runs/image/sample-pack", photos=1))
            self.assertEqual(created.status_code, 202, created.text)
            run = self.wait(created.json()["id"])
        self.assertEqual(run["status"], "completed", run["error"])

        # Both keys arrived, each at its own address only.
        self.assertTrue(all(MODEL_KEY in keys for _, path, keys in seen if path == "/v1/images/edits"))
        self.assertTrue(all(JUDGE_KEY in keys for _, path, keys in seen if path == "/v1/chat/completions"))
        self.assertIn("/v1/images/edits", [path for _, path, _ in seen])
        self.assertIn("/v1/chat/completions", [path for _, path, _ in seen])

        base = f"/app/runs/{run['id']}"
        records = self.client.get(f"{base}/records").json()["records"]
        events = self.client.get(f"{base}/events").json()
        history = self.client.get("/app/runs").text
        stream = self.client.get(f"{base}/stream").text
        self.assertEqual(len(commands), 1)
        for key in (MODEL_KEY, JUDGE_KEY):
            for text in (" ".join(map(str, commands[0])), created.text, json.dumps([run, records, events]),
                         history, stream, printed.getvalue(), "\n".join(logs.output)):
                self.assertNotIn(key, text)
        self.assert_not_on_disk(MODEL_KEY, JUDGE_KEY)

        # stub-echo changes nothing, so every picture fails the instruction check.
        summary = run["summary"]
        self.assertGreater(summary["failed"], 0)
        self.assertEqual(summary["failed"], len(records))
        self.assertEqual((summary["usable"], summary["needs_review"]), (0, 0))
        self.assertEqual(run["progress"], 1)
        self.assertTrue(all(any("Instruction failed" in reason for reason in r["reasons"]) for r in records))

        self.assertEqual([e["stage"] for e in events if e["type"] == "stage.started"],
                         ["prepare", "inference", "scoring"])
        progress = [event["progress"] for event in events if "progress" in event]
        self.assertEqual(progress, sorted(progress))
        checked = [event for event in events if event["type"] == "item.completed"]
        self.assertEqual(checked[-1]["counts"]["failed"], len(records))
        self.assertIn("event: run.completed", stream)

        for url in (records[0]["clean_url"], records[0]["edited_url"]):
            picture = self.client.get(url)
            self.assertEqual((picture.status_code, picture.headers["content-type"]), (200, "image/png"))
        for page in ("report.html", "review.html"):
            self.assertIn("text/html", self.client.get(f"{base}/files/{page}").headers["content-type"])
        for name in ("settings.json", "records.jsonl", "outputs/..%2Fsettings.json", "..%2Fworkbench.sqlite3"):
            self.assertEqual(self.client.get(f"{base}/files/{name}").status_code, 404, name)
        self.assertEqual(self.client.get("/app/datasets").json(), [])

    def test_pack_list_and_refused_packs(self) -> None:
        for folder in ("", "real", "group/inner"):
            path = self.root / "data-image" / folder
            path.mkdir(parents=True, exist_ok=True)
            (path / "items.jsonl").write_text('{"product_id": "a"}\n', encoding="utf-8")
        packs = self.client.get("/app/edit/packs").json()
        self.assertEqual([pack["name"] for pack in packs], [
            "runs/image/sample-pack", "data/image", "data/image/group/inner", "data/image/real"])
        self.assertEqual(packs[0], {"name": "runs/image/sample-pack", "photos": 1, "requests": 1,
                                    "pictures_per_photo": 6})
        with patch.object(editing.subprocess, "Popen") as started:
            for name in ("../secrets", "data/image/../real", str(self.root / "sample-pack"), "data/image/none"):
                reply = self.client.post("/app/edit/runs", json=self.form("http://127.0.0.1:9", pack=name))
                self.assertEqual(reply.status_code, 422, name)
            started.assert_not_called()

    def test_connection_check_never_makes_a_picture(self) -> None:
        with serve(image_stub.Handler) as (address, seen):
            openai = self.client.post("/app/edit/test", json=self.form(address))
            gemini = self.client.post("/app/edit/test", json=self.form(
                address, provider="gemini", address=f"{address}/v1beta"))
            account = f"{address}/accounts/{{account}}/ai/run"
            with patch.dict(editing.PROVIDER_ADDRESSES, cloudflare=account):
                cloudflare = self.client.post("/app/edit/test", json=self.form(
                    address, provider="cloudflare", address="", account_id="abc123"))
        self.assertEqual(openai.json(), {"connected": True, "model_key_checked": True, "judge_key_checked": True})
        self.assertEqual(gemini.status_code, 200, gemini.text)
        self.assertEqual(cloudflare.status_code, 502)  # the stub has no Cloudflare model search
        self.assertEqual({method for method, _, _ in seen}, {"GET"})
        self.assertIn("/accounts/abc123/ai/models/search?search=stub-echo", [path for _, path, _ in seen])
        for reply in (openai, gemini, cloudflare):
            self.assertNotIn("SECRET", reply.text)

    def test_cloudflare_account_goes_in_the_environment(self) -> None:
        started = Mock(side_effect=OSError(f"cannot start with {MODEL_KEY} and {JUDGE_KEY}"))
        form = self.form("http://127.0.0.1:9", provider="cloudflare", address="", account_id="abc123",
                         pack="runs/image/sample-pack")
        with patch.object(editing.subprocess, "Popen", started):
            run = self.wait(self.client.post("/app/edit/runs", json=form).json()["id"])
        command, options = started.call_args
        self.assertEqual(options["env"]["CLOUDFLARE_ACCOUNT_ID"], "abc123")
        self.assertIn("--max-products=5", command[0])
        self.assertFalse(any(part.startswith("--address") for part in command[0]))
        self.assertEqual(run["error"], "cannot start with [redacted] and [redacted]")
        self.assert_not_on_disk(MODEL_KEY, JUDGE_KEY)

    def test_invalid_requests_never_repeat_a_key(self) -> None:
        form = self.form("http://127.0.0.1:9", pack="runs/image/sample-pack")
        missing = {name: value for name, value in form.items() if name != "judge_model"}
        for body in (missing, {**form, "api_key": f"{MODEL_KEY} x"}, {**form, "judge_model": "STUB-ECHO"},
                     {**form, "provider": "cloudflare"}, {**form, "photos": 0}):
            reply = self.client.post("/app/edit/runs", json=body)
            self.assertEqual(reply.status_code, 422)
            self.assertNotIn("SECRET", reply.text)

    def test_provider_addresses_match_the_pipeline(self) -> None:
        source = (workbench.REPO_ROOT / "twisttest" / "image" / "adapters.py").read_text(encoding="utf-8")
        for address in editing.PROVIDER_ADDRESSES.values():
            self.assertIn(f'"{address}"', source)


class ScoringTests(Base):
    def test_numeric_answers_are_recognised(self) -> None:
        rows = [{"item_id": str(n), "question": "q", "answer": answer}
                for n, answer in enumerate(("4", "-2.5", "1,300", ".5"))]
        self.assertIs(self.import_text(rows)["numeric_answers"], True)
        for other in ("yes", "4 apples", "1,30", "NaN", "3/4"):
            mixed = [*rows, {"item_id": "last", "question": "q", "answer": other}]
            self.assertIs(self.import_text(mixed)["numeric_answers"], False, other)

    def test_a_sentence_needs_the_expected_answer_and_no_other(self) -> None:
        answers = ["green", "red", "dark green", "3", "5"]
        for said, expected, right in (
            ("The leaf is green", "green", True),
            ("It is evergreen", "green", False),
            ("Green or red", "green", False),
            ("It is dark green", "green", False),
            ("It is dark green", "dark green", True),
            ("It is dark green, or green", "dark green", False),
            ("There are 3 cars", "3", True),
            ("There are 3.5 cars", "3", False),
            ("There are 13 cars", "3", False),
            ("It is -3 degrees", "3", False),
            ("3 or 5", "3", False),
            ("", "green", False),
        ):
            with self.subTest(said=said, expected=expected):
                self.assertIs(workbench._score_image(said, expected, answers, "exact"), right)

    def run_images(self, replies: list, transform: str) -> tuple[dict, Mock]:
        picture = io.BytesIO()
        workbench.Image.new("RGB", (8, 8)).save(picture, format="PNG")
        name = f"{time.monotonic_ns()}.png"
        self.client.post("/app/assets", params={"filename": name}, content=picture.getvalue())
        rows = [{"item_id": "a", "question": "Colour?", "answer": "green", "image": name},
                {"item_id": "b", "question": "Colour?", "answer": "red", "image": name}]
        dataset = self.client.post("/app/datasets/import", params={"modality": "image"},
                                   content=json.dumps(rows)).json()
        client = Mock()
        client.chat.completions.create.side_effect = [
            reply if isinstance(reply, Exception)
            else SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])
            for reply in replies
        ]
        with patch.object(workbench, "OpenAI", return_value=client), \
                patch.object(workbench._adapter, "rate_limit_wait", return_value=0) as waited:
            created = self.client.post("/app/runs", json={
                "dataset_id": dataset["id"], "address": "http://127.0.0.1:9/v1", "model": "m",
                "image_transform": transform})
            run = self.wait(created.json()["id"], 10)
        self.waited = waited.call_count
        return run, client.chat.completions.create

    def test_original_and_altered_accuracy_are_separate_and_the_format_is_asked_for(self) -> None:
        run, asked = self.run_images(
            ["Answer: green", "The colour is red.", "Answer: red", "I cannot tell"], "grayscale")
        self.assertEqual(run["status"], "completed", run["error"])
        self.assertEqual(run["summary"]["original_accuracy"], 1)
        self.assertEqual(run["summary"]["altered_accuracy"], 0)
        text = asked.call_args_list[0].kwargs["messages"][0]["content"][0]["text"]
        self.assertIn("Answer: <answer>", text)

    def test_image_questions_wait_out_rate_limits(self) -> None:
        limited = RateLimitError("slow down", body=None, response=httpx.Response(
            429, request=httpx.Request("POST", "http://127.0.0.1:9")))
        run, asked = self.run_images([limited, limited, "Answer: green", "Answer: red"], "none")
        self.assertEqual((run["status"], run["summary"]["accuracy"]), ("completed", 1))
        self.assertIsNone(run["summary"]["altered_accuracy"])
        self.assertEqual((asked.call_count, self.waited), (4, 2))
        run, _ = self.run_images([limited] * 9, "none")
        self.assertEqual(run["status"], "failed")

    def test_exact_text_runs_use_the_short_answer_prompt_and_hide_the_key(self) -> None:
        dataset = self.import_text([{"item_id": "a", "question": "Is it 7?", "answer": "7"}])
        commands, prompts = [], []
        real, real_reply = subprocess.Popen, model_stub.reply_for

        def recording(command, **options):
            commands.append(command)
            return real(command, **options)

        def reply_for(text):
            prompts.append(text)
            return real_reply(text)

        for twists in ([], ["spacing"]):
            with serve(model_stub.Handler) as (address, seen), \
                    patch.object(model_stub, "reply_for", reply_for), \
                    patch.object(workbench.subprocess, "Popen", side_effect=recording):
                created = self.client.post("/app/runs", json={
                    "dataset_id": dataset["id"], "address": f"{address}/v1", "model": "stub",
                    "api_key": TEXT_KEY, "answer_mode": "exact", "text_twists": twists})
                run = self.wait(created.json()["id"])
            self.assertEqual((run["status"], run["summary"]["accuracy"]), ("completed", 1), run["error"])
            self.assertTrue(all(TEXT_KEY in keys for _, _, keys in seen))
        self.assertEqual(sum("twisttest.run_all" in command for command in commands), 1)
        self.assertNotIn(TEXT_KEY, str(commands))  # including what other libraries started
        self.assertGreaterEqual(len(prompts), 2)
        self.assertTrue(all("short text answer" in text and "math" not in text for text in prompts))
        self.assert_not_on_disk(TEXT_KEY)


if __name__ == "__main__":
    unittest.main()

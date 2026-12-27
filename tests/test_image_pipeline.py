"""Providers, runner, judge, verdicts and reports. Servers run on this computer only."""
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("cv2")

import numpy as np  # noqa: E402

from tools import make_sample_products as sample  # noqa: E402
from tools.stub_image_server import Handler as StubHandler  # noqa: E402
from twisttest.image import adapters, compare, run_all  # noqa: E402
from twisttest.image.accuracy import Accuracy, Demand  # noqa: E402
from twisttest.image.adapters import CallFailed, Edit, SetupError, edit  # noqa: E402
from twisttest.image.items import load_pack, png_bytes  # noqa: E402
from twisttest.image.judge import DEFECTS, Judge, questions_for, read_reply  # noqa: E402
from twisttest.image.preserve import Preservation  # noqa: E402
from twisttest.image.report import agreement, pick_failures  # noqa: E402
from twisttest.image.runner import Job, run_jobs  # noqa: E402
from twisttest.image.twists import parse_twists, prompt_typos  # noqa: E402
from twisttest.image.verdict import judge_output, usable  # noqa: E402

PHOTO = png_bytes(np.full((32, 32, 3), 255, np.uint8))
SECRET = "sk-test-only-123456"


@contextmanager
def serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


def scripted(*replies):
    """A server that gives these (status, body) replies in turn, and the headers it saw."""
    seen, waiting = [], list(replies)

    class Scripted(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers["Content-Length"]))
            seen.append(dict(self.headers))
            status, body = waiting.pop(0)
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    return Scripted, seen


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(adapters.time, "sleep", lambda seconds: None)


# --- providers ---------------------------------------------------------------


@pytest.mark.parametrize("provider, path, header", [
    ("openai", "/v1", "Authorization"), ("gemini", "/v1beta", "x-goog-api-key"),
    ("cloudflare", "/ai/run", "Authorization")])
def test_every_provider_returns_a_picture(provider, path, header):
    with serve(StubHandler) as address:
        answer = edit(provider, address + path, "stub-echo", "Do it", PHOTO, SECRET)
    assert answer.image == PHOTO and answer.seconds > 0 and answer.retries == 0


def test_rate_limits_and_server_errors_are_retried():
    good = {"data": [{"b64_json": __import__("base64").b64encode(PHOTO).decode()}]}
    handler, seen = scripted((429, {"error": {"message": "slow down"}}), (500, {}), (200, good))
    with serve(handler) as address:
        answer = edit("openai", address, "m", "r", PHOTO, SECRET)
    assert answer.image == PHOTO and answer.retries == 2
    assert seen[0]["Authorization"] == f"Bearer {SECRET}"


def test_a_refusal_is_an_answer_but_a_wrong_key_stops_everything():
    refusal = {"error": {"code": "moderation_blocked", "message": "not allowed"}}
    handler, _ = scripted((400, refusal), (401, {"error": {"message": "bad key"}}),
                          (400, {"error": {"message": "size is invalid"}}))
    with serve(handler) as address:
        answer = edit("openai", address, "m", "r", PHOTO, SECRET)
        assert answer.image is None and "moderation_blocked" in answer.note
        with pytest.raises(SetupError):
            edit("openai", address, "m", "r", PHOTO, SECRET)
        with pytest.raises(CallFailed, match="size is invalid"):
            edit("openai", address, "m", "r", PHOTO, SECRET)


@pytest.mark.parametrize("body", [
    {"error": {"message": "Rate limit exceeded (limit: 0 requests per day on Free Tier)."}},
    {"success": False, "errors": [{"code": 4006, "message": "you have used up your daily free allocation"}]},
])
def test_a_used_up_allowance_stops_at_once_instead_of_retrying(body):
    handler, seen = scripted((429, body))
    with serve(handler) as address, pytest.raises(SetupError, match="no allowance left"):
        edit("cloudflare", address, "m", "r", PHOTO, SECRET)
    assert len(seen) == 1


def test_cloudflare_photos_stay_under_its_limit(monkeypatch, capsys):
    argv = ["--provider", "cloudflare", "--model", "@cf/x/y", "--key-env", "K", "--judge-address", "http://j",
            "--judge-model", "j", "--judge-key-env", "K"]
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "abc123")
    args = run_all.parse_args(argv)
    assert args.max_side == 504 and args.address.endswith("/accounts/abc123/ai/run")
    with pytest.raises(SystemExit):
        run_all.parse_args([*argv, "--max-side", "1024"])
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID")
    with pytest.raises(SystemExit):
        run_all.parse_args(argv)
    assert "CLOUDFLARE_ACCOUNT_ID" in capsys.readouterr().err


def test_googles_wrong_key_reply_stops_everything_with_a_short_message():
    handler, _ = scripted((400, [{"error": {"code": 400, "message": "API key not valid."}}]))
    with serve(handler) as address, pytest.raises(SetupError) as caught:
        edit("gemini", address, "m", "r", PHOTO, SECRET)
    assert str(caught.value) == "HTTP 400: 400 API key not valid."


def test_gemini_answering_with_words_only_is_no_picture():
    reply = {"steps": [{"type": "model_output", "content": [{"type": "text", "text": "I cannot."}]}]}
    handler, _ = scripted((200, reply))
    with serve(handler) as address:
        assert edit("gemini", address, "m", "r", PHOTO, SECRET) == Edit(None, pytest.approx(0, abs=5), 0, "I cannot.")


# --- runner ------------------------------------------------------------------


def _jobs(count):
    return [Job(f"i{n}__run1", f"i{n}", None, "original", 1, f"request {n}", PHOTO) for n in range(count)]


def test_answers_keep_their_order_and_are_paid_for_once(tmp_path):
    calls = []

    def call(job):
        calls.append(job.record_id)
        if job.item_id == "i1":
            raise CallFailed("connection lost")
        return Edit(PHOTO if job.item_id != "i2" else None, 1.5, note="refused" if job.item_id == "i2" else "")

    def go():
        return run_jobs(_jobs(5), {"model": "m"}, tmp_path / "cache", tmp_path / "out", call, 3, lambda s: None)

    first = go()
    assert [r["item_id"] for r in first] == ["i0", "i1", "i2", "i3", "i4"]
    assert [r["status"] for r in first] == ["ok", "call_failed", "no_picture", "ok", "ok"]
    calls.clear()
    again = go()
    assert calls == ["i1__run1"]  # only the technical failure is tried again
    assert again == first


# --- judge and verdict -------------------------------------------------------


@pytest.fixture(scope="module")
def items(tmp_path_factory):
    return load_pack(sample.write_pack(tmp_path_factory.mktemp("pack"), products=2))


def _answers(item, **changes):
    answers = {name: {"answer": "no" if name in DEFECTS else "yes", "why": "w"} for name in questions_for(item)}
    for name, answer in changes.items():
        answers[name] = {"answer": answer, "why": "because"}
    return answers


def test_judge_replies_are_read_strictly():
    questions = {"a": "?", "b": "?"}
    text = '```json\n{"answers": {"a": {"answer": "YES", "why": "x"}, "b": {"answer": "maybe"}}}\n```'
    assert {k: v["answer"] for k, v in read_reply(text, questions).items()} == {"a": "yes", "b": "unsure"}
    assert read_reply("Looks great!", questions) is None
    assert read_reply('{"answers": "yes"}', questions) is None


def test_an_unreadable_judge_leads_to_review_not_to_a_pass(items, tmp_path):
    asked = []
    judge = Judge("http://x", "j", "k", tmp_path, ask_fn=lambda *a: asked.append(a) or "Looks great!")
    picture = np.zeros((8, 8, 3), np.uint8)
    answers = judge.look(items[0], picture, picture)
    assert len(asked) == 2
    assert usable(judge_output(Preservation("pass"), Accuracy(), answers)) is None


def test_everything_passing_is_usable(items):
    checks = judge_output(Preservation("pass"), Accuracy(), _answers(items[0]))
    assert usable(checks) is True and checks["accuracy"]["status"] == "n/a"


@pytest.mark.parametrize("measured, demands, changes, check, status, verdict", [
    (Preservation("fail", ["label"]), [], {}, "preservation", "fail", False),
    (Preservation("pass"), [], {"label_same": "no"}, "preservation", "review", None),
    (Preservation(None), [], {}, "preservation", "pass", True),
    (Preservation(None), [], {"product_same": "no"}, "preservation", "fail", False),
    (Preservation("pass"), [], {"instruction_1": "no"}, "instruction", "fail", False),
    (Preservation("pass"), [], {"instruction_1": "unsure"}, "instruction", "review", None),
    (Preservation("pass"), [], {"defect_floating": "yes"}, "quality", "fail", False),
    (Preservation("pass"), [Demand("add_text", "fail", "x")], {"add_text": "yes"}, "accuracy", "review", None),
    (Preservation("pass"), [Demand("add_text", "fail", "x")], {"add_text": "no"}, "accuracy", "fail", False),
    (Preservation("fail", ["x"]), [], {"instruction_1": "unsure"}, "instruction", "review", False),
])
def test_verdict_rules(items, measured, demands, changes, check, status, verdict):
    item = items[1] if demands else items[0]
    checks = judge_output(measured, Accuracy(demands), _answers(item, **changes))
    assert checks[check]["status"] == status
    assert usable(checks) is verdict


# --- harder versions ---------------------------------------------------------


def test_typos_leave_quoted_text_alone_and_repeat_exactly(items):
    item = items[1]
    changed = prompt_typos(item, 1.0, 42)
    assert changed != item.request and '"SALE"' in changed
    assert changed == prompt_typos(item, 1.0, 42)


@pytest.mark.parametrize("spec", ["fog", "blurry_photo:0", "blurry_photo:x", "photo_resave:0.5"])
def test_bad_versions_are_refused(spec):
    with pytest.raises(ValueError):
        parse_twists([spec])


# --- reports -----------------------------------------------------------------


def _record(name, correct=False, preservation="fail", kind="original"):
    checks = {c: {"status": "pass", "by": "code", "reasons": []} for c in
              ("preservation", "accuracy", "instruction", "quality")}
    checks["preservation"]["status"] = preservation
    return {"record_id": name, "item_id": name[0], "kind": kind, "correct": correct, "checks": checks}


def test_failed_examples_cover_different_requests_first():
    records = [_record("a1"), _record("a2"), _record("b1", preservation="pass"), _record("c1", correct=True)]
    assert [r["record_id"] for r in pick_failures(records, 2)] == ["a1", "b1"]


def test_agreement_counts_what_people_failed_and_we_passed():
    records = [_record("a1"), _record("b1", preservation="pass"), _record("c1", preservation="review")]
    ratings = [{"record_id": r["record_id"], "preservation": "fail"} for r in records]
    row = agreement(records, ratings)["preservation"]
    assert (row["n"], row["agreed"], row["we_passed"], row["people_failed_them"]) == (2, 1, 1, 1)
    assert row["indicative_only"] is True


# --- the whole run, against the fake server ----------------------------------


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    pytest.importorskip("rapidocr")
    root = tmp_path_factory.mktemp("runs")
    pack = sample.write_pack(root / "pack", products=2)
    patch = pytest.MonkeyPatch()
    patch.setenv("TEST_IMAGE_KEY", SECRET)

    def go(model, run_id, *extra):
        return run_all.main([
            "--pack", str(pack), "--provider", "openai", "--address", f"{address}/v1", "--model", model,
            "--key-env", "TEST_IMAGE_KEY", "--judge-address", f"{address}/v1", "--judge-model", "stub-judge",
            "--judge-key-env", "TEST_IMAGE_KEY", "--price-per-image", "0.05", "--clean-runs", "1",
            "--twists", "prompt_typos", "photo_resave", "--out-root", str(root), "--run-id", run_id, *extra])

    with serve(StubHandler) as address:
        assert go("stub-good", "good") == 0
        assert go("stub-echo", "echo") == 0
        yield root, go
    patch.undo()


def _report(root, run_id):
    return json.loads((root / run_id / "report.json").read_text(encoding="utf-8"))


def test_a_good_model_passes_and_one_that_does_nothing_fails_the_instruction(runs):
    good, echo = _report(runs[0], "good"), _report(runs[0], "echo")
    assert good["usable"]["rate"] == 1 and good["cost"]["per_usable"] == 0.05
    assert echo["usable"]["rate"] == 0 and echo["cost"]["per_usable"] is None
    assert echo["checks"]["preservation"]["rate"] == 1
    assert echo["checks"]["instruction"]["rate"] == 0


def test_the_report_is_one_file_and_says_it_is_sample_data(runs):
    page = (runs[0] / "echo" / "report.html").read_text(encoding="utf-8")
    assert "SAMPLE DATA" in page and "data:image/jpeg;base64," in page
    assert 'src="outputs/' not in page and "nobody has confirmed" in page


def test_the_key_is_never_written(runs):
    for path in runs[0].rglob("*"):
        if path.is_file():
            assert SECRET.encode() not in path.read_bytes(), path


def test_starting_again_changes_nothing_and_other_settings_are_refused(runs, capsys):
    root, go = runs
    before = (root / "good" / "records.jsonl").read_bytes()
    assert go("stub-good", "good") == 0
    assert "from cache" in capsys.readouterr().out
    assert (root / "good" / "records.jsonl").read_bytes() == before
    assert go("stub-good", "good", "--seed", "7") == 1
    assert "different settings (seed)" in capsys.readouterr().err


def test_comparison_needs_the_same_test(runs, tmp_path):
    root, _ = runs
    reports = compare.load([root / "good", root / "echo"])
    page = compare.render(reports)
    assert page.index("stub-good") < page.index("stub-echo")
    other = _report(root, "echo")
    other["comparable_settings"]["seed"] = 7
    (tmp_path / "report.json").write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(ValueError, match="different seed"):
        compare.load([root / "good", tmp_path])


def test_plan_only_calls_nothing_and_a_missing_key_is_named(tmp_path, capsys, monkeypatch):
    pack = sample.write_pack(tmp_path, products=1)
    monkeypatch.delenv("NO_SUCH_KEY", raising=False)
    argv = ["--pack", str(pack), "--provider", "gemini", "--model", "m", "--key-env", "NO_SUCH_KEY",
            "--judge-address", "http://127.0.0.1:9/v1", "--judge-model", "j", "--judge-key-env", "NO_SUCH_KEY",
            "--price-per-image", "0.1", "--out-root", str(tmp_path / "out")]
    assert run_all.main([*argv, "--plan-only"]) == 0
    assert "up to 12 pictures (at most $1.20)" in capsys.readouterr().out
    assert run_all.main(argv) == 1
    assert "NO_SUCH_KEY is not set" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run_all.main([*argv[:5], "J", *argv[6:]])  # the judge may not test itself


def test_two_runs_saving_the_same_judge_answer_do_not_collide(items, tmp_path, monkeypatch):
    monkeypatch.setattr("twisttest.image.judge.time.sleep", lambda seconds: None)
    reply = json.dumps({"answers": _answers(items[0])})
    judge = Judge("http://x", "j", "k", tmp_path, ask_fn=lambda *a: reply)
    real, failures = judge._cache.get_or_call, [PermissionError("in use")]

    def busy_once(*args):
        if failures:
            raise failures.pop()
        return real(*args)

    monkeypatch.setattr(judge._cache, "get_or_call", busy_once)
    picture = np.zeros((8, 8, 3), np.uint8)
    assert judge.look(items[0], picture, picture)["instruction_1"]["answer"] == "yes"


def test_human_ratings_appear_after_rebuilding_the_report(runs):
    from twisttest.image.report import write_report

    folder = runs[0] / "echo"
    records = [json.loads(line) for line in (folder / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    ratings = folder / "human_ratings-ana.jsonl"
    ratings.write_text("".join(json.dumps({"record_id": r["record_id"], "instruction": "fail",
                                           "preservation": "pass"}) + "\n" for r in records), encoding="utf-8")
    try:
        report = write_report(folder)
        page = (folder / "report.html").read_text(encoding="utf-8")
    finally:
        ratings.unlink()
        write_report(folder)
    assert report["agreement"]["instruction"]["rate"] == 1 and report["raters"] == 1
    assert "good enough to use" in page and "nobody has confirmed" not in page


def test_a_busy_judge_is_asked_again(items, tmp_path, monkeypatch):
    import httpx
    from openai import InternalServerError

    monkeypatch.setattr("twisttest.image.judge.time.sleep", lambda seconds: None)
    busy = InternalServerError("busy", body=None, response=httpx.Response(503, request=httpx.Request("POST", "http://x")))
    replies = [busy, busy, json.dumps({"answers": _answers(items[0])})]

    def ask(*args):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    picture = np.zeros((8, 8, 3), np.uint8)
    answers = Judge("http://x", "j", "k", tmp_path, ask_fn=ask).look(items[0], picture, picture)
    assert answers["instruction_1"]["answer"] == "yes" and not replies

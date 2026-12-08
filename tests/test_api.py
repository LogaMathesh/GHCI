import json

import pytest
from fastapi.testclient import TestClient

from tools.make_sample_records import main as make_sample
from twisttest.report import api
from twisttest.report.build import main as build_main


@pytest.fixture
def runs_dir(tmp_path):
    folder = tmp_path / "runs"
    make_sample(["--items", "40", "--out-dir", str(folder / "demo")])
    return folder


@pytest.fixture
def client(runs_dir):
    return TestClient(api.create_app(runs_dir))


def snapshot(folder):
    return {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def test_health(client):
    response = client.get("/health")
    assert (response.status_code, response.json()) == (200, {"status": "ok"})


def test_build_then_read(client, runs_dir, tmp_path):
    listed = {"run_id": "demo", "has_report_json": False, "has_report_html": False}
    assert client.get("/runs").json() == [listed]
    for kind in ("json", "html"):
        response = client.get(f"/runs/demo/report.{kind}")
        assert response.status_code == 404
        assert response.json()["detail"] == "Report not built yet: POST /runs/demo/build"

    built = client.post("/runs/demo/build")
    assert built.status_code == 200
    report = client.get("/runs/demo/report.json")
    assert report.status_code == 200
    assert built.json() == {"run_id": "demo", "twists": 5, "controls": 1,
                            "limitations": len(report.json()["run_info"]["limitations"])}
    page = client.get("/runs/demo/report.html")
    assert page.status_code == 200
    assert page.headers["content-type"] == "text/html; charset=utf-8"
    assert 'id="headline"' in page.text
    assert client.get("/runs").json() == [{**listed, "has_report_json": True, "has_report_html": True}]

    # The same files as the command line writes.
    build_main(["--run-dir", str(runs_dir / "demo"), "--out", str(tmp_path / "cli")])
    for name in ("report.json", "report.html"):
        assert (tmp_path / "cli" / name).read_bytes() == (runs_dir / "demo" / name).read_bytes()


def test_runs_lists_only_usable_folders(client, runs_dir):
    make_sample(["--items", "5", "--out-dir", str(runs_dir / "a-first")])
    make_sample(["--items", "5", "--out-dir", str(runs_dir / ".hidden")])
    make_sample(["--items", "5", "--out-dir", str(runs_dir / "with space")])
    (runs_dir / "empty").mkdir()
    (runs_dir / "file.txt").touch()
    assert [run["run_id"] for run in client.get("/runs").json()] == ["a-first", "demo"]


def test_missing_runs_folder(tmp_path):
    client = TestClient(api.create_app(tmp_path / "nowhere"))
    assert client.get("/runs").json() == []
    assert "No runs found" in client.get("/").text


def test_runs_dir_comes_from_the_environment(runs_dir, monkeypatch):
    monkeypatch.setenv("TWISTTEST_RUNS_DIR", str(runs_dir))
    assert len(TestClient(api.create_app()).get("/runs").json()) == 1


@pytest.mark.parametrize("name", ["records.jsonl", "validated.jsonl"])
def test_build_names_a_missing_file(client, runs_dir, name):
    (runs_dir / "demo" / name).unlink()
    response = client.post("/runs/demo/build")
    assert response.status_code == 422
    assert name in response.json()["detail"]


@pytest.mark.parametrize("line, message", [
    ("{oops", "records.jsonl, line 1"),
    ('{"kind": "original"}', "without the field 'item_id'"),
    ('{"kind": "original", "model": ["m"], "item_id": "a", "run": 1, "correct": true}', "TypeError"),
    ('{"kind": "original", "model": "m", "item_id": "a", "run": 1, "correct": true}\n' * 2,
     "duplicate original"),
])
def test_bad_input_is_422_and_keeps_the_old_report(client, runs_dir, line, message):
    client.post("/runs/demo/build")
    before = client.get("/runs/demo/report.json").content
    (runs_dir / "demo" / "records.jsonl").write_text(line, encoding="utf-8")
    response = client.post("/runs/demo/build")
    assert response.status_code == 422
    assert message in response.json()["detail"] and "Traceback" not in response.text
    assert client.get("/runs/demo/report.json").content == before


UNSAFE = ["..", "%2e%2e", "%2e%2e%2foutside", "..%5Coutside", "a%2Fb", ".hidden", "with%20space",
          "C:%5CWindows", "%2Fetc", "demo.", "demo%0A", "DEMO", "NUL", "file.txt", "missing"]


@pytest.mark.parametrize("run_id", UNSAFE)
def test_unsafe_names_are_404(client, runs_dir, tmp_path, run_id):
    # Real runs behind the bad names, so that only the name check can refuse them.
    for folder in (tmp_path, tmp_path / "outside", runs_dir / "a" / "b", runs_dir / ".hidden",
                   runs_dir / "with space"):
        make_sample(["--items", "3", "--out-dir", str(folder)])
        (folder / "report.json").write_text('"secret"', encoding="utf-8")
        (folder / "report.html").write_text("secret", encoding="utf-8")
    (runs_dir / "file.txt").touch()
    before = snapshot(tmp_path)
    for response in (client.get(f"/runs/{run_id}/report.json"),
                     client.get(f"/runs/{run_id}/report.html"),
                     client.post(f"/runs/{run_id}/build")):
        assert response.status_code == 404
        assert "secret" not in response.text
    assert snapshot(tmp_path) == before


def test_absolute_path_is_404(client, tmp_path):
    make_sample(["--items", "3", "--out-dir", str(tmp_path / "outside")])
    before = snapshot(tmp_path)
    for path in (str(tmp_path / "outside"), (tmp_path / "outside").as_posix()):
        assert client.post(f"/runs/{path}/build").status_code == 404
        assert client.get(f"/runs/{path}/report.json").status_code == 404
    assert snapshot(tmp_path) == before


def test_links_out_of_the_run_folder_are_refused(client, runs_dir, tmp_path):
    secret = tmp_path / "secret.json"
    secret.write_text('"secret"', encoding="utf-8")
    try:
        (runs_dir / "demo" / "report.json").symlink_to(secret)
        (runs_dir / "linked").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("creating links needs extra rights on this computer")
    assert client.get("/runs/demo/report.json").status_code == 404
    assert client.post("/runs/demo/build").status_code == 422
    assert client.post("/runs/linked/build").status_code == 404
    assert secret.read_text(encoding="utf-8") == '"secret"'


def test_index_lists_runs(client, runs_dir):
    make_sample(["--items", "5", "--out-dir", str(runs_dir / "-v1.0_b-")])
    client.post("/runs/demo/build")
    page = client.get("/")
    assert page.status_code == 200
    assert '<a href="/runs/demo/report.html">' in page.text
    assert "<strong>-v1.0_b-</strong>: not built yet: POST /runs/-v1.0_b-/build" in page.text


def test_index_escapes_names():
    # The name rule already refuses such names; escaping is the second line of defence.
    page = api._index_page([{"run_id": '"><script>', "has_report_json": True, "has_report_html": True}])
    assert "<script>" not in page and "&quot;&gt;&lt;script&gt;" in page


def test_server_listens_on_this_computer_only(monkeypatch):
    calls = []
    monkeypatch.setattr(api.uvicorn, "run", lambda app, **options: calls.append(options))
    api.main(["--port", "8123"])
    assert calls == [{"host": "127.0.0.1", "port": 8123}]


def test_report_json_is_served_unchanged(client, runs_dir):
    client.post("/runs/demo/build")
    content = client.get("/runs/demo/report.json").content
    assert content == (runs_dir / "demo" / "report.json").read_bytes()
    assert json.loads(content)["run_info"]["run_id"] == "sample"

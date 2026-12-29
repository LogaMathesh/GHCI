"""A thin web wrapper that lists, builds and serves reports.

For local use only: there is no login, so it listens on 127.0.0.1 and must not
be exposed to a network. It reads and writes only inside the runs folder and
never calls a model or the network.

    python -m twisttest.report.api --port 8000

The runs folder is the environment variable TWISTTEST_RUNS_DIR, or else "runs".
"""

from __future__ import annotations

import argparse
import logging
import os
import re
from html import escape
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse

from twisttest.report.build import build_report, write_report

RUN_ID = re.compile(r"[A-Za-z0-9._-]+")
REQUIRED = ("records.jsonl", "validated.jsonl")
USED_FILES = REQUIRED + (
    "items.jsonl",
    "run_manifest.json",
    "validator_summary.json",
    "handcheck.jsonl",
    "NOTE.txt",
    "report.json",
    "report.html",
)
logger = logging.getLogger(__name__)


def _run_folder(runs_dir: Path, run_id: str) -> Path | None:
    """The run's folder, or None if the name is not allowed or there is no such folder."""
    if not RUN_ID.fullmatch(run_id) or run_id.startswith("."):
        return None
    folder = (runs_dir / run_id).resolve()
    # Comparing the name too refuses links, and Windows aliases such as "run." for "run".
    if folder.parent != runs_dir or folder.name != run_id or not folder.is_dir():
        return None
    return folder


def _stays_inside(folder: Path, name: str) -> bool:
    """False if the file is a link that leads out of the folder."""
    return (folder / name).resolve().parent == folder


def _list_runs(runs_dir: Path) -> list[dict]:
    if not runs_dir.is_dir():
        return []
    runs = []
    for run_id in sorted(child.name for child in runs_dir.iterdir()):
        folder = _run_folder(runs_dir, run_id)
        if folder and all((folder / name).is_file() for name in REQUIRED):
            runs.append(
                {
                    "run_id": run_id,
                    "has_report_json": (folder / "report.json").is_file(),
                    "has_report_html": (folder / "report.html").is_file(),
                }
            )
    return runs


def _index_page(runs: list[dict]) -> str:
    lines = []
    for run in runs:
        run_id = escape(run["run_id"])
        links = [
            f'<a href="/runs/{run_id}/report.{kind}">report.{kind}</a>'
            for kind in ("html", "json")
            if run[f"has_report_{kind}"]
        ]
        status = ", ".join(links) or f"not built yet: POST /runs/{run_id}/build"
        lines.append(f"<li><strong>{run_id}</strong>: {status}</li>")
    body = f"<ul>{''.join(lines)}</ul>" if lines else "<p>No runs found.</p>"
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>Twist Test runs</title><style>:root { color-scheme: light dark; } "
        "body { font: 16px/1.6 system-ui, sans-serif; max-width: 800px; margin: 32px auto; "
        "padding: 0 20px; }</style></head>"
        f"<body><h1>Twist Test runs</h1>{body}</body></html>\n"
    )


def create_app(runs_dir: str | Path | None = None) -> FastAPI:
    root = Path(runs_dir or os.environ.get("TWISTTEST_RUNS_DIR") or "runs").resolve()
    # FastAPI's own docs pages load scripts from the internet, so they are off.
    app = FastAPI(title="Twist Test reports", docs_url=None, redoc_url=None)

    def find_run(run_id: str) -> Path:
        folder = _run_folder(root, run_id)
        if folder is None:
            raise HTTPException(404, "Run not found")
        return folder

    def read_report(run_id: str, name: str) -> bytes:
        folder = find_run(run_id)
        if not (folder / name).is_file() or not _stays_inside(folder, name):
            raise HTTPException(404, f"Report not built yet: POST /runs/{run_id}/build")
        return (folder / name).read_bytes()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _index_page(_list_runs(root))

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/runs")
    def runs() -> list[dict]:
        return _list_runs(root)

    @app.get("/runs/{run_id}/report.json")
    def report_json(run_id: str) -> Response:
        return Response(read_report(run_id, "report.json"), media_type="application/json")

    @app.get("/runs/{run_id}/report.html")
    def report_html(run_id: str) -> HTMLResponse:
        return HTMLResponse(read_report(run_id, "report.html"))

    @app.post("/runs/{run_id}/build")
    def build(run_id: str) -> dict:
        folder = find_run(run_id)
        for name in USED_FILES:
            if not _stays_inside(folder, name):
                raise HTTPException(422, f"{name} is a link that leads out of the run folder")
        try:
            report = build_report(run_dir=folder)
            write_report(report, folder)
        except (OSError, ValueError) as error:
            raise HTTPException(422, str(error)) from error
        except KeyError as error:
            raise HTTPException(422, f"an input file has a row without the field {error}") from error
        except Exception as error:  # e.g. a field of the wrong type
            logger.exception("could not build the report for run %s", run_id)
            raise HTTPException(
                422, f"could not build the report: {type(error).__name__}: {error}"
            ) from error
        return {
            "run_id": run_id,
            "twists": len(report["twists"]),
            "controls": len(report["controls"]),
            "limitations": len(report["run_info"]["limitations"]),
        }

    return app


app = create_app()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve the reports on this computer only.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()

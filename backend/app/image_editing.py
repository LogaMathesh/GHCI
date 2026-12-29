"""Workbench API for testing image-editing models with twisttest.image.run_all."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote
from uuid import uuid4

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import app.workbench as workbench

SAMPLE_PACK = workbench.REPO_ROOT / "runs" / "image" / "sample-pack"
PACKS_ROOT = workbench.REPO_ROOT / "data" / "image"
# As in twisttest/image/adapters.py, which cannot be imported in this process.
PROVIDER_ADDRESSES = {
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "cloudflare": "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run",
}
IMAGE_KEY_ENV = "WORKBENCH_IMAGE_KEY"
JUDGE_KEY_ENV = "WORKBENCH_JUDGE_KEY"
# By default run_all asks each clean request twice, plus four harder versions.
PICTURES_PER_REQUEST = 6
CHECK_NAMES = ("preservation", "accuracy", "instruction", "quality")
OUTCOMES = {
    "usable": "usable",
    "failed_check": "failed",
    "no_picture": "failed",
    "needs_review": "needs_review",
    "call_failed": "call_failed",
}
STAGES = {"=== make pictures": "inference", "=== check pictures": "scoring"}
PROGRESS_LINE = re.compile(r"(\d+)/(\d+) (\S+): (\w+)")
RUN_FILE = re.compile(
    r"report\.html|review\.html|(?:photos|variants|outputs)/[A-Za-z0-9][A-Za-z0-9._-]*\.png"
)
API_KEY = re.compile(r"[\x21-\x7e]+")
logger = logging.getLogger(__name__)
router = APIRouter(prefix="/app", tags=["image editing"])


class EditConnection(BaseModel):
    provider: Literal["cloudflare", "gemini", "openai"]
    address: str = Field(default="", max_length=2048)
    account_id: str = Field(default="", max_length=64)
    model: str = Field(min_length=1, max_length=256)
    api_key: str = Field(min_length=1, max_length=4096)
    judge_address: str = Field(min_length=1, max_length=2048)
    judge_model: str = Field(min_length=1, max_length=256)
    judge_key: str = Field(min_length=1, max_length=4096)


class EditRunRequest(EditConnection):
    pack: str = Field(min_length=1, max_length=512)
    photos: int = Field(default=5, ge=1, le=100)


def _redact(text: str, keys: tuple[str, ...]) -> str:
    for key in keys:
        text = text.replace(key, "[redacted]")
    return text


def _checked(request: EditConnection) -> EditConnection:
    """The request without stray spaces, or a 422 that never repeats a key."""
    clean = request.model_copy(update={
        name: getattr(request, name).strip()
        for name in ("address", "account_id", "model", "api_key",
                     "judge_address", "judge_model", "judge_key")
    })
    for name, label in (("api_key", "The model key"), ("judge_key", "The judge key")):
        if not API_KEY.fullmatch(getattr(clean, name)):
            raise HTTPException(422, f"{label} is empty or has characters that keys never contain.")
    if not clean.model or not clean.judge_model:
        raise HTTPException(422, "Give both a model name and a judge model name.")
    if clean.model.casefold() == clean.judge_model.casefold():
        raise HTTPException(422, "The judge must be a different model from the one being tested.")
    if clean.provider == "cloudflare":
        if not re.fullmatch(r"[A-Za-z0-9]+", clean.account_id):
            raise HTTPException(422, "Give your Cloudflare account ID (letters and digits only).")
    elif clean.address:
        workbench._validate_endpoint(clean.address)
    workbench._validate_endpoint(clean.judge_address)
    return clean


def _packs() -> dict[str, Path]:
    """The packs that may be used: name -> items.jsonl."""
    found = {"runs/image/sample-pack": SAMPLE_PACK / "items.jsonl"}
    if PACKS_ROOT.is_dir():
        for path in sorted(PACKS_ROOT.rglob("items.jsonl"), key=lambda found: found.parent.parts):
            folder = path.parent.relative_to(PACKS_ROOT).as_posix()
            found["data/image" if folder == "." else f"data/image/{folder}"] = path
    return {name: path for name, path in found.items() if path.is_file()}


@router.get("/edit/packs")
def list_packs() -> list[dict[str, Any]]:
    rows = []
    for name, path in _packs().items():
        try:
            items = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
                     if line.strip()]
            photos = len({item["product_id"] for item in items})
        except (OSError, ValueError, KeyError, TypeError):
            items, photos = [], 0  # still listed; starting it explains what is wrong
        rows.append({
            "name": name,
            "photos": photos,
            "requests": len(items),
            "pictures_per_photo": math.ceil(len(items) / photos * PICTURES_PER_REQUEST) if photos else 0,
        })
    return rows


def _look_up(who: str, url: str, headers: dict[str, str]) -> bool:
    """Ask for model information only. True if the server confirmed the key, False if it
    cannot say. The server's own error text is not repeated: some include part of the key."""
    try:
        with httpx.Client(timeout=15, follow_redirects=False) as client:
            code = client.get(url, headers=headers).status_code
    except (httpx.HTTPError, httpx.InvalidURL) as error:
        raise HTTPException(502, f"{who}: no answer from the server ({type(error).__name__}).") from None
    if code == 200:
        return True
    if code in (404, 405, 501) and who != "Cloudflare" and not url.startswith(PROVIDER_ADDRESSES["gemini"]):
        return False  # many compatible servers have no model list
    reason = {
        400: "the key or the request was refused",
        401: "the key was refused",
        403: "the key is not allowed to do this",
        404: "the account or model was not found",
        429: "rate limited, try again in a minute",
    }.get(code, "unexpected answer")
    raise HTTPException(502, f"{who}: {reason} (HTTP {code}).")


@router.post("/edit/test")
def test_edit_connection(request: EditConnection) -> dict[str, Any]:
    """Check both addresses and keys by reading model information. Never makes a picture."""
    config = _checked(request)
    bearer = {"Authorization": f"Bearer {config.api_key}"}
    address = (config.address or PROVIDER_ADDRESSES[config.provider]).rstrip("/")
    if config.provider == "cloudflare":
        base = PROVIDER_ADDRESSES["cloudflare"].format(account=config.account_id)
        search = quote(config.model.rsplit("/", 1)[-1], safe="")
        model_key_ok = _look_up("Cloudflare", f"{base.removesuffix('/run')}/models/search?search={search}", bearer)
    elif config.provider == "gemini":
        name = quote(config.model.removeprefix("models/"), safe="")
        model_key_ok = _look_up("Image model", f"{address}/models/{name}", {"x-goog-api-key": config.api_key})
    else:
        model_key_ok = _look_up("Image model", f"{address}/models", bearer)
    judge_key_ok = _look_up("Judge", f"{config.judge_address.rstrip('/')}/models",
                        {"Authorization": f"Bearer {config.judge_key}"})
    return {"connected": True, "model_key_checked": model_key_ok, "judge_key_checked": judge_key_ok}


@router.post("/edit/runs", status_code=202)
def create_edit_run(request: EditRunRequest) -> dict[str, Any]:
    config = _checked(request)
    if request.pack not in _packs():
        raise HTTPException(422, "Choose a pack from the list.")
    run_id, now = uuid4().hex, workbench._utcnow()
    dataset_id = f"pack:{request.pack}"
    endpoint = "cloudflare" if config.provider == "cloudflare" else (
        config.address or PROVIDER_ADDRESSES[config.provider])
    # What the run screen shows. Keys are left out on purpose.
    edit = {
        "provider": config.provider, "pack": request.pack, "photos": request.photos,
        "judge_address": config.judge_address, "judge_model": config.judge_model,
    }
    workbench._ensure_store()
    with workbench._connect() as connection:
        # Runs must point to a dataset row, so each pack gets one. It is never listed.
        connection.execute(
            "INSERT OR IGNORE INTO datasets VALUES (?, ?, 'image_edit', 0, '[]', ?)",
            (dataset_id, request.pack, now),
        )
        connection.execute(
            """INSERT INTO runs
            (id, dataset_id, status, modality, model, endpoint, runs_per_item, temperature,
             image_transform, edit_json, total_records, created_at, updated_at)
            VALUES (?, ?, 'pending', 'image_edit', ?, ?, 1, 0, 'none', ?, 0, ?, ?)""",
            (run_id, dataset_id, config.model, endpoint, json.dumps(edit), now, now),
        )
    workbench._event(run_id, "run.created", {"status": "pending"})
    workbench._executor.submit(_execute, run_id, config, request.pack, request.photos)
    row = workbench._run_row(run_id)
    assert row is not None
    return workbench._run_response(row)


def _command(run_id: str, config: EditConnection, pack: Path, photos: int) -> list[str]:
    command = [
        sys.executable, "-m", "twisttest.image.run_all",
        f"--pack={pack}",
        f"--max-products={photos}",
        f"--provider={config.provider}",
        f"--model={config.model}",
        f"--key-env={IMAGE_KEY_ENV}",
        f"--judge-address={config.judge_address}",
        f"--judge-model={config.judge_model}",
        f"--judge-key-env={JUDGE_KEY_ENV}",
        f"--run-id={run_id}",
        f"--out-root={workbench.RUNS_DIR}",
    ]
    if config.address and config.provider != "cloudflare":
        command.append(f"--address={config.address}")
    return command


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _reasons(record: dict[str, Any]) -> list[str]:
    """Why an output is not usable, one line per failed or undecided check."""
    reasons = []
    for name in CHECK_NAMES:
        check = (record.get("checks") or {}).get(name, {})
        if check.get("status") in ("fail", "review"):
            word = "failed" if check["status"] == "fail" else "undecided"
            reasons.append(f"{name.capitalize()} {word}: {'; '.join(check['reasons']) or 'no detail given'}")
    if record.get("note") and record.get("failure_type") in ("no_picture", "call_failed"):
        reasons.append(record["note"])
    return reasons


class _Run:
    """Follows one run_all process and saves what it reports."""

    def __init__(self, run_id: str, model: str, keys: tuple[str, ...]) -> None:
        self.run_id, self.model, self.keys = run_id, model, keys
        self.folder = workbench.RUNS_DIR / run_id
        self.stage: str | None = None
        self.counts = dict.fromkeys(("usable", "failed", "needs_review", "call_failed"), 0)
        self.made: dict[str, dict[str, Any]] = {}  # generations by record_id
        self.products: dict[str, str] = {}  # item_id -> product_id

    def start_stage(self, stage: str) -> None:
        if self.stage:
            workbench._event(self.run_id, "stage.completed", {"stage": self.stage})
        self.stage = stage
        if stage == "scoring":
            self.made = {row["record_id"]: row for row in _read_rows(self.folder / "generations.jsonl")}
            self.products = {
                row["item_id"]: row["product_id"] for row in _read_rows(self.folder / "items.jsonl")
            }
        workbench._update_run(self.run_id, status="running", current_stage=stage, completed_records=0)
        workbench._event(self.run_id, "stage.started", {"stage": stage, "completed_records": 0})

    def record(self, record_id: str, failure: str, reasons: list[str] | None) -> dict[str, Any]:
        """One picture for the screen. reasons is None until run_all has written them."""
        made = self.made[record_id]
        files = f"/app/runs/{self.run_id}/files"
        return {
            "record_id": record_id,
            "item_id": made["item_id"],
            "iteration": made["run"],
            "kind": made["kind"],
            "variant_id": made["variant_id"],
            "modality": "image_edit",
            "model": self.model,
            "question": made["request_sent"],
            "clean_url": f"{files}/photos/{self.products[made['item_id']]}.png",
            "edited_url": f"{files}/{made['output']}" if made["output"] else None,
            "outcome": OUTCOMES[failure],
            "reasons": None if reasons is None else [_redact(text, self.keys) for text in reasons],
        }

    def read_line(self, line: str) -> None:
        if line in STAGES:
            self.start_stage(STAGES[line])
            return
        found = PROGRESS_LINE.match(line)
        if not found or self.stage not in STAGES.values():
            return
        done, total, record_id, result = int(found[1]), int(found[2]), found[3], found[4]
        if self.stage == "scoring" and (record_id not in self.made or result not in OUTCOMES):
            return
        workbench._update_run(self.run_id, completed_records=done, total_records=total)
        payload: dict[str, Any] = {"completed_records": done, "total_records": total}
        row = workbench._run_row(self.run_id)
        assert row is not None
        payload["progress"] = workbench._progress(row)
        if self.stage == "inference":
            workbench._event(self.run_id, "picture.made", payload)
            return
        self.counts[OUTCOMES[result]] += 1
        workbench._event(self.run_id, "item.completed", {
            **payload, "counts": self.counts, "record": self.record(record_id, result, None),
        })

    def finish(self) -> None:
        rows = _read_rows(self.folder / "records.jsonl")
        counts = dict.fromkeys(self.counts, 0)
        for row in rows:
            failure = row["failure_type"] or "usable"
            counts[OUTCOMES[failure]] += 1
            workbench._insert_record(self.run_id, self.record(row["record_id"], failure, _reasons(row)))
        decided = counts["usable"] + counts["failed"]
        summary = {
            "records": len(rows), "correct": counts["usable"], "incorrect": counts["failed"],
            "accuracy": counts["usable"] / decided if decided else None, **counts,
        }
        workbench._event(self.run_id, "stage.completed", {"stage": self.stage})
        workbench._update_run(
            self.run_id, status="completed", current_stage=None,
            completed_records=len(rows), total_records=len(rows), summary_json=json.dumps(summary),
        )
        workbench._event(self.run_id, "run.completed", {"summary": summary})


def _why(tail: list[str], code: int) -> str:
    """run_all's own explanation when it gave one, otherwise its last lines."""
    for line in reversed(tail):
        for mark in ("Stopped: ", "run_all.py: error: "):
            if mark in line:
                return line.split(mark, 1)[1]
    return f"The image test failed (exit {code}): {'; '.join(tail[-5:])}"


def _execute(run_id: str, config: EditConnection, pack: str, photos: int) -> None:
    keys = (config.api_key, config.judge_key)
    run = _Run(run_id, config.model, keys)
    process = None
    try:
        run.start_stage("prepare")
        env = {
            **os.environ, "PYTHONIOENCODING": "utf-8",
            IMAGE_KEY_ENV: config.api_key, JUDGE_KEY_ENV: config.judge_key,
        }
        if config.provider == "cloudflare":
            env["CLOUDFLARE_ACCOUNT_ID"] = config.account_id
        process = subprocess.Popen(
            _command(run_id, config, _packs()[pack], photos),
            cwd=workbench.REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
        assert process.stdout is not None
        tail: list[str] = []
        for raw in process.stdout:
            line = raw.rstrip()
            if line:
                tail = [*tail, line][-15:]
                run.read_line(line)
        code = process.wait()
        if code != 0:
            raise RuntimeError(_why(tail, code))
        run.finish()
    except Exception as error:
        logger.error("Image editing run %s failed (%s)", run_id, type(error).__name__)
        message = _redact(str(error) or type(error).__name__, keys)
        workbench._event(run_id, "stage.failed", {"stage": run.stage, "error": message})
        workbench._update_run(run_id, status="failed", current_stage=None, error=message)
        workbench._event(run_id, "run.failed", {"error": message})
    finally:
        if process is not None and process.poll() is None:
            process.kill()  # never leave a process that keeps paying for pictures


@router.get("/runs/{run_id}/files/{name:path}")
def get_edit_file(run_id: str, name: str) -> FileResponse:
    """The report, the rating page and the pictures. The rating page links to outputs/ next to it."""
    row = workbench._run_row(run_id)
    if row is None or row["modality"] != "image_edit" or not RUN_FILE.fullmatch(name):
        raise HTTPException(404, "File not found")
    folder = (workbench.RUNS_DIR / run_id).resolve()
    path = (folder / name).resolve()
    if not path.is_relative_to(folder) or not path.is_file():
        raise HTTPException(404, "File not found")
    return FileResponse(path, media_type="text/html" if path.suffix == ".html" else "image/png")

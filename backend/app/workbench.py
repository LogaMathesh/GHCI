"""Local workbench API for importing datasets and observing model evaluations."""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.util
import io
import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, StreamingResponse
from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

RUNS_DIR = Path(__file__).resolve().parents[1] / "runs"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_DATASET_ITEMS = 5000
REPO_ROOT = Path(__file__).resolve().parents[2]
SHORT_ANSWER_PROMPT = REPO_ROOT / "twisttest" / "prompts" / "short_answer_v1.txt"
IMAGE_ANSWER_REQUEST = (
    "Look at the image and answer the question. The last line of your reply must be exactly:\n"
    "Answer: <answer>\n"
    "On that line write the answer only: no explanation and no full sentence."
)
logger = logging.getLogger(__name__)
router = APIRouter(prefix="/app", tags=["workbench"])
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="workbench-run")
_secrets: dict[str, str] = {}
_secrets_lock = threading.Lock()


def _load_pipeline_adapter():
    """The pipeline's adapter, for its retry rules. Loaded by path because in this
    process the name ``twisttest`` means backend/twisttest, an older copy."""
    path = REPO_ROOT / "twisttest" / "runner" / "adapter.py"
    spec = importlib.util.spec_from_file_location("pipeline_adapter", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_adapter = _load_pipeline_adapter()


class ModelConnection(BaseModel):
    address: str = Field(min_length=1, max_length=2048)
    model: str = Field(min_length=1, max_length=256)
    api_key: str = Field(default="local", max_length=4096)


class ModelProbe(ModelConnection):
    modality: Literal["text", "image"] = "text"


class WorkbenchRunRequest(ModelConnection):
    dataset_id: str = Field(min_length=1, max_length=64)
    runs: int = Field(default=1, ge=1, le=20)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    image_transform: Literal["none", "grayscale", "low_resolution"] = "none"
    answer_mode: Literal["numeric", "exact"] = "exact"
    text_twists: list[
        Literal["typos", "digits_as_words", "arabic_digits", "rename_person", "spacing", "casing"]
    ] = Field(default_factory=list, max_length=6)


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _db_path() -> Path:
    return RUNS_DIR / "workbench.sqlite3"


@contextmanager
def _connect():
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(_db_path(), timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _ensure_store() -> None:
    with _connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS assets (
                id TEXT PRIMARY KEY,
                original_name TEXT NOT NULL,
                path TEXT NOT NULL,
                content_type TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS datasets (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                modality TEXT NOT NULL,
                item_count INTEGER NOT NULL,
                items_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                dataset_id TEXT NOT NULL,
                status TEXT NOT NULL,
                modality TEXT NOT NULL,
                model TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                runs_per_item INTEGER NOT NULL,
                temperature REAL NOT NULL,
                image_transform TEXT NOT NULL,
                answer_mode TEXT NOT NULL DEFAULT 'exact',
                text_twists_json TEXT NOT NULL DEFAULT '[]',
                edit_json TEXT,
                total_records INTEGER NOT NULL,
                completed_records INTEGER NOT NULL DEFAULT 0,
                current_stage TEXT,
                summary_json TEXT,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(dataset_id) REFERENCES datasets(id)
            );
            CREATE TABLE IF NOT EXISTS run_events (
                run_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                created_at TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY(run_id, seq),
                FOREIGN KEY(run_id) REFERENCES runs(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS run_records (
                run_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                record_json TEXT NOT NULL,
                PRIMARY KEY(run_id, seq),
                FOREIGN KEY(run_id) REFERENCES runs(id) ON DELETE CASCADE
            );
            """
        )
        columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(runs)").fetchall()
        }
        if "text_twists_json" not in columns:
            connection.execute(
                "ALTER TABLE runs ADD COLUMN text_twists_json TEXT NOT NULL DEFAULT '[]'"
            )
        if "edit_json" not in columns:
            connection.execute("ALTER TABLE runs ADD COLUMN edit_json TEXT")
        if "answer_mode" not in columns:
            connection.execute(
                "ALTER TABLE runs ADD COLUMN answer_mode TEXT NOT NULL DEFAULT 'exact'"
            )


def recover_interrupted_runs() -> None:
    _ensure_store()
    with _connect() as connection:
        now = _utcnow()
        connection.execute(
            """
            UPDATE runs SET status = 'failed', error = ?, updated_at = ?
            WHERE status IN ('pending', 'running')
            """,
            ("The server restarted before this run finished.", now),
        )


def _validate_endpoint(address: str) -> None:
    parsed = urlparse(address)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise HTTPException(
            status_code=422,
            detail="Endpoint must be an http(s) base URL without embedded credentials, query, or fragment.",
        )


def _asset_row(asset_id: str) -> sqlite3.Row | None:
    _ensure_store()
    with _connect() as connection:
        return connection.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()


def _resolve_image_names(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    _ensure_store()
    with _connect() as connection:
        rows = connection.execute("SELECT id, original_name FROM assets").fetchall()
    by_name: dict[str, list[str]] = {}
    for row in rows:
        by_name.setdefault(row["original_name"], []).append(row["id"])
    resolved = []
    for item in items:
        if not isinstance(item, dict) or item.get("image_asset_id"):
            resolved.append(item)
            continue
        name = item.get("image", item.get("image_filename"))
        if not isinstance(name, str) or not name.strip():
            resolved.append(item)
            continue
        choices = by_name.get(Path(name.replace("\\", "/")).name, [])
        if len(choices) != 1:
            raise HTTPException(
                422,
                f"Image reference {name!r} must match exactly one uploaded filename.",
            )
        resolved.append({**item, "image_asset_id": choices[0]})
    return resolved


def _image_bytes(asset_id: str) -> tuple[bytes, str]:
    row = _asset_row(asset_id)
    if row is None:
        raise ValueError(f"Unknown image asset: {asset_id}")
    path = Path(row["path"]).resolve()
    asset_root = (RUNS_DIR / "assets").resolve()
    if path.parent != asset_root or not path.is_file():
        raise ValueError(f"Image asset is missing or outside the asset store: {asset_id}")
    return path.read_bytes(), row["content_type"]


def _validate_item_rows(items: Any, modality: str) -> list[dict[str, Any]]:
    if modality not in {"text", "image"}:
        raise HTTPException(422, "modality must be 'text' or 'image'")
    if not isinstance(items, list) or not items:
        raise HTTPException(422, "Dataset must contain at least one item")
    if len(items) > MAX_DATASET_ITEMS:
        raise HTTPException(413, f"Dataset exceeds the {MAX_DATASET_ITEMS} item limit")

    checked: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise HTTPException(422, f"Item {index} must be a JSON object")
        item_id = item.get("item_id", item.get("id", f"item-{index}"))
        question, answer = item.get("question"), item.get("answer")
        if not isinstance(item_id, str) or not item_id.strip():
            raise HTTPException(422, f"Item {index} needs a non-empty item_id")
        if item_id in seen:
            raise HTTPException(422, f"Duplicate item_id: {item_id}")
        if not isinstance(question, str) or not question.strip():
            raise HTTPException(422, f"Item {item_id} needs a non-empty question")
        if not isinstance(answer, str) or not answer.strip():
            raise HTTPException(422, f"Item {item_id} needs a non-empty answer")
        row = {
            "item_id": item_id,
            "benchmark": item.get("benchmark", "custom"),
            "question": question.strip(),
            "answer": answer.strip(),
        }
        if not isinstance(row["benchmark"], str) or not row["benchmark"].strip():
            raise HTTPException(422, f"Item {item_id} has an invalid benchmark")
        if modality == "image":
            asset_id = item.get("image_asset_id")
            if not isinstance(asset_id, str) or _asset_row(asset_id) is None:
                raise HTTPException(422, f"Item {item_id} needs a previously uploaded image_asset_id")
            row["image_asset_id"] = asset_id
        elif item.get("image_asset_id"):
            raise HTTPException(422, f"Text item {item_id} cannot reference an image")
        seen.add(item_id)
        checked.append(row)
    return checked


def _parse_dataset_body(raw: bytes, content_type: str) -> tuple[list[dict[str, Any]], str | None]:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise HTTPException(400, "Dataset file must be UTF-8 encoded") from error
    if "csv" in content_type.lower() or text.lstrip().startswith(("item_id,", "id,", "question,")):
        try:
            rows = list(csv.DictReader(io.StringIO(text)))
        except csv.Error as error:
            raise HTTPException(400, f"Invalid CSV: {error}") from error
        return rows, None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed_rows = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                parsed_rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise HTTPException(400, f"Invalid JSON/JSONL at line {line_number}") from error
        return parsed_rows, None
    if isinstance(parsed, list):
        return parsed, None
    if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
        return parsed["items"], parsed.get("name")
    if isinstance(parsed, dict):
        return [parsed], None
    raise HTTPException(422, "JSON dataset must be an array or an object with an items array")


def _event(run_id: str, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    _ensure_store()
    created_at = _utcnow()
    with _connect() as connection:
        next_seq = connection.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM run_events WHERE run_id = ?",
            (run_id,),
        ).fetchone()[0]
        connection.execute(
            "INSERT INTO run_events VALUES (?, ?, ?, ?, ?)",
            (run_id, next_seq, event_type, created_at, json.dumps(payload, ensure_ascii=False)),
        )
    return {"id": next_seq, "type": event_type, "created_at": created_at, **payload}


def _update_run(run_id: str, **updates: Any) -> None:
    allowed = {
        "status", "total_records", "completed_records", "current_stage", "summary_json", "error",
        "updated_at",
    }
    if set(updates) - allowed:
        raise ValueError("Unsupported run update field")
    updates["updated_at"] = _utcnow()
    assignments = ", ".join(f"{field} = ?" for field in updates)
    with _connect() as connection:
        connection.execute(
            f"UPDATE runs SET {assignments} WHERE id = ?",
            (*updates.values(), run_id),
        )


def _run_row(run_id: str) -> sqlite3.Row | None:
    _ensure_store()
    with _connect() as connection:
        return connection.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()


def _progress(row: sqlite3.Row) -> float:
    share = row["completed_records"] / row["total_records"] if row["total_records"] else 0
    if row["modality"] != "image_edit" or row["status"] == "completed":
        return share
    # Every picture is first made, then checked.
    return share / 2 + (0.5 if row["current_stage"] == "scoring" else 0)


def _run_response(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "dataset_id": row["dataset_id"],
        "status": row["status"],
        "modality": row["modality"],
        "model": row["model"],
        "endpoint": row["endpoint"],
        "runs_per_item": row["runs_per_item"],
        "temperature": row["temperature"],
        "image_transform": row["image_transform"],
        "answer_mode": row["answer_mode"],
        "text_twists": json.loads(row["text_twists_json"]),
        "edit": json.loads(row["edit_json"]) if row["edit_json"] else None,
        "total_records": row["total_records"],
        "completed_records": row["completed_records"],
        "progress": _progress(row),
        "current_stage": row["current_stage"],
        "summary": json.loads(row["summary_json"]) if row["summary_json"] else None,
        "error": row["error"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _prepare_image(
    image_data: bytes, content_type: str, transform: str, output_path: Path
) -> tuple[bytes, str, str]:
    if transform == "none":
        extension = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}[
            content_type
        ]
        output_path = output_path.with_suffix(extension)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(image_data)
        return image_data, content_type, output_path.name
    with Image.open(io.BytesIO(image_data)) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        if transform == "grayscale":
            image = ImageOps.grayscale(image).convert("RGB")
        elif transform == "low_resolution":
            image.thumbnail((256, 256), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        prepared = buffer.getvalue()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(prepared)
    return prepared, "image/png", output_path.name


def _answer_text(output: str) -> str:
    matches = re.findall(r"(?im)^\s*(?:answer|label)\s*:\s*(.+?)\s*$", output)
    return (matches[-1] if matches else output).strip().rstrip(".")


def _score(prediction: str, expected: str, answer_mode: str) -> bool:
    normalized_prediction = " ".join(prediction.casefold().split()).strip()
    normalized_expected = " ".join(expected.casefold().split()).strip()
    if normalized_prediction == normalized_expected:
        return True
    if answer_mode == "exact":
        return False
    try:
        predicted_number = Decimal(normalized_prediction.replace(",", ""))
        expected_number = Decimal(
            normalized_expected.replace(",", "")
        )
        return predicted_number.is_finite() and expected_number.is_finite() and (
            predicted_number == expected_number
        )
    except (InvalidOperation, ValueError):
        return False


def _whole_word(text: str) -> re.Pattern[str]:
    """Finds text as a whole word or phrase, and "3" not inside "3.5", "1,300" or "-3"."""
    minus = r"(?<![-\u2212])" if text[:1].isdigit() else ""
    return re.compile(rf"(?<!\w)(?<!\d[.,]){minus}{re.escape(text)}(?!\w)(?![.,]\d)")


def _score_image(prediction: str, expected: str, answers: list[str], answer_mode: str) -> bool:
    """Like _score, but also accepts a sentence that contains the expected answer as a
    whole word and none of the dataset's other answers."""
    if _score(prediction, expected, answer_mode):
        return True
    said, wanted = (" ".join(text.casefold().split()) for text in (prediction, expected))
    if not _whole_word(wanted).search(said):
        return False
    rest = _whole_word(wanted).sub(" | ", said)
    for answer in {" ".join(answer.casefold().split()) for answer in answers} - {wanted}:
        # "green" inside the expected "dark green" is not another answer.
        inside = _whole_word(answer).search(wanted)
        if _whole_word(answer).search(rest if inside else said):
            return False
    return True


NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+", re.ASCII)


def _all_numbers(items: list[dict[str, Any]]) -> bool:
    return all(NUMBER.fullmatch(item["answer"]) for item in items)


def _complete(client: OpenAI, **request: Any) -> Any:
    """One chat completion, retried the way twisttest/runner/adapter.py does."""
    failures = rate_limits = 0
    while True:
        try:
            return client.chat.completions.create(**request)
        except (APITimeoutError, APIConnectionError):
            if failures == _adapter.RETRIES:
                raise
            time.sleep(_adapter.BACKOFF_SECONDS * 2**failures)
            failures += 1
        except RateLimitError as error:
            if rate_limits == _adapter.RATE_LIMIT_RETRIES:
                raise
            rate_limits += 1
            time.sleep(_adapter.rate_limit_wait(error, rate_limits))


def _accuracy(records: list[dict[str, Any]]) -> float | None:
    return sum(record["correct"] is True for record in records) / len(records) if records else None


def _insert_record(run_id: str, record: dict[str, Any]) -> int:
    with _connect() as connection:
        seq = connection.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM run_records WHERE run_id = ?",
            (run_id,),
        ).fetchone()[0]
        connection.execute(
            "INSERT INTO run_records VALUES (?, ?, ?)",
            (run_id, seq, json.dumps(record, ensure_ascii=False)),
        )
    run_directory = RUNS_DIR / run_id
    run_directory.mkdir(parents=True, exist_ok=True)
    with (run_directory / "workbench_records.jsonl").open(
        "a", encoding="utf-8", newline="\n"
    ) as output:
        output.write(json.dumps(record, ensure_ascii=False) + "\n")
        output.flush()
    return seq


def _workbench_records(run_id: str) -> list[dict[str, Any]]:
    _ensure_store()
    with _connect() as connection:
        rows = connection.execute(
            "SELECT record_json FROM run_records WHERE run_id = ? ORDER BY seq", (run_id,)
        ).fetchall()
    return [json.loads(row["record_json"]) for row in rows]


def _text_pipeline(run_id: str, row: sqlite3.Row, items: list[dict[str, Any]], api_key: str) -> None:
    run_directory = RUNS_DIR / run_id
    input_directory = RUNS_DIR / "datasets"
    input_directory.mkdir(parents=True, exist_ok=True)
    items_path = input_directory / f"{row['dataset_id']}.jsonl"
    with items_path.open("w", encoding="utf-8", newline="\n") as output:
        for item in items:
            output.write(json.dumps(item, ensure_ascii=False) + "\n")

    command = [
        sys.executable,
        "-m",
        "twisttest.run_all",
        "--items",
        str(items_path),
        "--seed",
        "42",
        "--model",
        row["model"],
        "--address",
        row["endpoint"],
        "--originals-runs",
        str(row["runs_per_item"]),
        "--twisted-runs",
        "1",
        "--temperature",
        str(row["temperature"]),
        "--answer-mode",
        row["answer_mode"],
        "--run-id",
        run_id,
        "--out-root",
        str(RUNS_DIR),
        "--skip-model-checks-for-safe",
    ]
    for twist in json.loads(row["text_twists_json"]):
        command.extend(["--twists", twist])

    phase_for_stage = {
        "copy items": "prepare",
        "generate variants": "prepare",
        "validate": "validate",
        "run originals": "inference",
        "run twisted": "inference",
        "write run_manifest": "scoring",
        "build report": "scoring",
        "check files": "scoring",
    }
    input_by_id = {item["item_id"]: item for item in items}
    seen_records: set[str] = set()
    last_phase: str | None = None
    tail: list[str] = []
    # The key goes in the environment: other programs can read a command line.
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "OPENAI_API_KEY": api_key or "local"}
    process = subprocess.Popen(
        command,
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if process.stdout is None:
        raise RuntimeError("Could not read pipeline output")

    def collect_records() -> None:
        records_path = run_directory / "records.jsonl"
        if not records_path.is_file():
            return
        variants_by_id: dict[str, dict[str, Any]] = {}
        variants_path = run_directory / "variants.jsonl"
        if variants_path.is_file():
            for raw in variants_path.read_text(encoding="utf-8").splitlines():
                if raw.strip():
                    variant = json.loads(raw)
                    variants_by_id[variant["variant_id"]] = variant
        with records_path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    saved = json.loads(line)
                except json.JSONDecodeError:
                    continue
                record_id = saved.get("record_id")
                if not isinstance(record_id, str) or record_id in seen_records:
                    continue
                variant = variants_by_id.get(saved.get("variant_id"))
                item = input_by_id.get(saved.get("item_id"), {})
                record = {
                    "record_id": record_id,
                    "item_id": saved.get("item_id", ""),
                    "iteration": saved.get("run", 1),
                    "modality": "text",
                    "model": saved.get("model", row["model"]),
                    "question": variant["question"] if variant else item.get("question", ""),
                    "answer": variant["answer"] if variant else item.get("answer", ""),
                    "image_asset_id": None,
                    "processed_image_url": None,
                    "image_transform": "none",
                    "kind": saved.get("kind", "original"),
                    "model_output": saved.get("model_output", ""),
                    "prediction": saved.get("extracted_answer") or "",
                    "correct": saved.get("correct"),
                }
                seen_records.add(record_id)
                _insert_record(run_id, record)
                completed = len(seen_records)
                _update_run(run_id, completed_records=completed)
                current = _run_row(run_id)
                _event(
                    run_id,
                    "item.completed",
                    {
                        "item_id": record["item_id"],
                        "iteration": record["iteration"],
                        "record": record,
                        "completed_records": completed,
                        "total_records": current["total_records"],
                    },
                )

    _update_run(run_id, status="running")
    for line in process.stdout:
        clean_line = line.rstrip()
        if clean_line:
            tail.append(clean_line)
            tail = tail[-15:]
        if clean_line.startswith("=== "):
            stage_name = clean_line[4:]
            phase = next(
                (
                    value
                    for label, value in phase_for_stage.items()
                    if stage_name.startswith(label)
                ),
                None,
            )
            if phase and phase != last_phase:
                if last_phase:
                    _event(run_id, "stage.completed", {"stage": last_phase})
                if phase == "inference":
                    validated = run_directory / "validated.jsonl"
                    if validated.is_file():
                        passed = sum(
                            1
                            for raw in validated.read_text(encoding="utf-8").splitlines()
                            if raw.strip() and json.loads(raw).get("validator_status") == "passed"
                        )
                        _update_run(
                            run_id,
                            total_records=len(items) * row["runs_per_item"] + passed,
                        )
                _update_run(run_id, current_stage=phase)
                _event(run_id, "stage.started", {"stage": phase})
                last_phase = phase
        if re.match(r"^\d+/\d+:", clean_line):
            collect_records()

    return_code = process.wait()
    collect_records()
    if return_code != 0:
        raise RuntimeError(
            f"Text robustness pipeline failed (exit {return_code}): {'; '.join(tail)}"
        )
    if last_phase:
        _event(run_id, "stage.completed", {"stage": last_phase})
    report_path = run_directory / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    records = _workbench_records(run_id)
    correct = sum(record["correct"] is True for record in records)
    incorrect = sum(record["correct"] is False for record in records)
    summary = {
        "records": len(records),
        "correct": correct,
        "incorrect": incorrect,
        "unreadable": sum(record["correct"] is None for record in records),
        "accuracy": correct / (correct + incorrect) if correct + incorrect else None,
        "original_accuracy": report.get("reproduced", {}).get("accuracy"),
        "twists": report.get("twists", []),
    }
    _event(run_id, "run.completed", {"summary": summary})
    current = _run_row(run_id)
    _update_run(
        run_id,
        status="completed",
        current_stage=None,
        completed_records=len(records),
        total_records=max(len(records), current["total_records"]),
        summary_json=json.dumps(summary),
    )


def _execute_run(run_id: str) -> None:
    row = _run_row(run_id)
    if row is None:
        return
    with _connect() as connection:
        dataset = connection.execute(
            "SELECT items_json FROM datasets WHERE id = ?", (row["dataset_id"],)
        ).fetchone()
    if dataset is None:
        _update_run(run_id, status="failed", error="Dataset was removed.")
        _event(run_id, "run.failed", {"error": "Dataset was removed."})
        return
    items = json.loads(dataset["items_json"])
    with _secrets_lock:
        api_key = _secrets.get(run_id, "local")
    endpoint = row["endpoint"]
    model_name = row["model"]
    records: list[dict[str, Any]] = []
    run_directory = RUNS_DIR / run_id
    manifest = {
        "run_id": run_id,
        "dataset_id": row["dataset_id"],
        "modality": row["modality"],
        "model": model_name,
        "endpoint": endpoint,
        "runs_per_item": row["runs_per_item"],
        "temperature": row["temperature"],
        "image_transform": row["image_transform"],
        "answer_mode": row["answer_mode"],
        "text_twists": json.loads(row["text_twists_json"]),
        "created_at": row["created_at"],
    }
    total = row["total_records"]
    completed = 0
    answers = [item["answer"] for item in items]
    try:
        if row["modality"] == "text" and json.loads(row["text_twists_json"]):
            _text_pipeline(run_id, row, items, api_key)
            return
        client = OpenAI(base_url=endpoint, api_key=api_key, timeout=60, max_retries=0)
        run_directory.mkdir(parents=True, exist_ok=True)
        (run_directory / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        stages = ("prepare", "validate", "inference", "scoring")
        for stage in stages:
            _update_run(run_id, status="running", current_stage=stage)
            _event(run_id, "stage.started", {"stage": stage})
            if stage == "prepare":
                if not items:
                    raise ValueError("Dataset has no items.")
            elif stage == "validate":
                for item in items:
                    if row["modality"] == "image":
                        _image_bytes(item["image_asset_id"])
            elif stage == "inference":
                for item in items:
                    for iteration in range(1, row["runs_per_item"] + 1):
                        transforms = (
                            ["none", row["image_transform"]]
                            if row["modality"] == "image"
                            and row["image_transform"] != "none"
                            else [row["image_transform"]]
                        )
                        for transform in transforms:
                            input_variant = "original" if transform == "none" else transform
                            _event(
                                run_id,
                                "item.started",
                                {
                                    "item_id": item["item_id"],
                                    "iteration": iteration,
                                    "input_variant": input_variant,
                                },
                            )
                            image_url = None
                            if row["modality"] == "image":
                                source, content_type = _image_bytes(item["image_asset_id"])
                                processed_path = (
                                    run_directory
                                    / "processed"
                                    / f"item-{completed + 1}-{iteration}.png"
                                )
                                transformed, processed_type, processed_filename = _prepare_image(
                                    source,
                                    content_type,
                                    transform,
                                    processed_path,
                                )
                                image_url = f"/app/runs/{run_id}/processed/{processed_filename}"
                                image_data = base64.b64encode(transformed).decode("ascii")
                                message_content: str | list[dict[str, Any]] = [
                                    {
                                        "type": "text",
                                        "text": f"{item['question']}\n{IMAGE_ANSWER_REQUEST}",
                                    },
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": f"data:{processed_type};base64,{image_data}"
                                        },
                                    },
                                ]
                            elif row["answer_mode"] == "exact":
                                message_content = SHORT_ANSWER_PROMPT.read_text(
                                    encoding="utf-8"
                                ).replace("{question}", item["question"])
                            else:
                                message_content = (
                                    f"{item['question']}\n"
                                    "Answer briefly with only the final answer."
                                )
                            response = _complete(
                                client,
                                model=model_name,
                                messages=[{"role": "user", "content": message_content}],
                                temperature=row["temperature"],
                            )
                            output = response.choices[0].message.content
                            if not isinstance(output, str):
                                raise ValueError(
                                    f"Model returned no text content for item {item['item_id']}"
                                )
                            prediction = _answer_text(output)
                            record = {
                                "record_id": (
                                    f"{item['item_id']}__run{iteration}__{input_variant}"
                                ),
                                "item_id": item["item_id"],
                                "iteration": iteration,
                                "input_variant": input_variant,
                                "modality": row["modality"],
                                "model": model_name,
                                "question": item["question"],
                                "answer": item["answer"],
                                "image_asset_id": item.get("image_asset_id"),
                                "processed_image_url": image_url,
                                "image_transform": transform,
                                "model_output": output,
                                "prediction": prediction,
                                "correct": (
                                    _score_image(
                                        prediction, item["answer"], answers, row["answer_mode"]
                                    )
                                    if row["modality"] == "image"
                                    else _score(prediction, item["answer"], row["answer_mode"])
                                ),
                            }
                            records.append(record)
                            _insert_record(run_id, record)
                            completed += 1
                            _update_run(run_id, completed_records=completed)
                            _event(
                                run_id,
                                "item.completed",
                                {
                                    "item_id": item["item_id"],
                                    "iteration": iteration,
                                    "record": record,
                                    "completed_records": completed,
                                    "total_records": total,
                                },
                            )
            elif stage == "scoring":
                correct = sum(record["correct"] is True for record in records)
            _event(run_id, "stage.completed", {"stage": stage})

        summary = {
            "records": len(records),
            "correct": correct,
            "incorrect": len(records) - correct,
            "unreadable": 0,
            "accuracy": _accuracy(records),
        }
        if row["modality"] == "image":
            summary["original_accuracy"] = _accuracy(
                [record for record in records if record["input_variant"] == "original"]
            )
            summary["altered_accuracy"] = _accuracy(
                [record for record in records if record["input_variant"] != "original"]
            )
        _event(run_id, "run.completed", {"summary": summary})
        _update_run(
            run_id,
            status="completed",
            current_stage=None,
            summary_json=json.dumps(summary),
        )
    except Exception as error:
        logger.error("Workbench run %s failed (%s)", run_id, type(error).__name__)
        message = str(error).replace(api_key, "[redacted]") if api_key else str(error)
        current = _run_row(run_id)
        if current is not None and current["current_stage"]:
            _event(
                run_id,
                "stage.failed",
                {"stage": current["current_stage"], "error": message},
            )
        _event(run_id, "run.failed", {"error": message})
        _update_run(run_id, status="failed", current_stage=None, error=message)
    finally:
        with _secrets_lock:
            _secrets.pop(run_id, None)


@router.post("/models/test")
def test_model_connection(config: ModelProbe) -> dict[str, Any]:
    _validate_endpoint(config.address)
    try:
        client = OpenAI(base_url=config.address, api_key=config.api_key, timeout=15, max_retries=0)
        models = client.models.list()
        available = [
            getattr(model, "id", "")
            for model in getattr(models, "data", [])
            if getattr(model, "id", "")
        ]
        return {
            "connected": True,
            "model": config.model,
            "modality": config.modality,
            "image_payload_verified": False if config.modality == "image" else None,
            "available_models": available,
        }
    except Exception as error:
        logger.warning("Model endpoint check failed: %s", type(error).__name__)
        message = str(error).replace(config.api_key, "[redacted]") if config.api_key else str(error)
        raise HTTPException(
            status_code=502,
            detail=f"Endpoint check failed ({type(error).__name__}): {message}",
        ) from error


@router.post("/assets", status_code=status.HTTP_201_CREATED)
async def upload_asset(
    request: Request,
    filename: str = Query(default="image"),
) -> dict[str, Any]:
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"Image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit")
    raw = await request.body()
    if not raw:
        raise HTTPException(422, "Image upload is empty")
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"Image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image_format = image.format
            width, height = image.size
            if width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(413, "Image dimensions exceed the 40-megapixel limit")
            image.verify()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(422, "Upload must be a valid PNG, JPEG, or WebP image") from error
    content_types = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
    content_type = content_types.get(image_format or "")
    if content_type is None:
        raise HTTPException(422, "Only PNG, JPEG, and WebP images are supported")
    safe_name = Path(filename.replace("\\", "/")).name.strip() or "image"
    asset_id = uuid4().hex
    extension = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}[content_type]
    asset_dir = RUNS_DIR / "assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    path = asset_dir / f"{asset_id}{extension}"
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    _ensure_store()
    with _connect() as connection:
        connection.execute(
            "INSERT INTO assets VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                asset_id,
                safe_name,
                str(path.resolve()),
                content_type,
                width,
                height,
                digest,
                _utcnow(),
            ),
        )
    return {
        "id": asset_id,
        "filename": safe_name,
        "content_type": content_type,
        "width": width,
        "height": height,
        "sha256": digest,
        "url": f"/app/assets/{asset_id}",
    }


@router.get("/assets/{asset_id}")
def get_asset(asset_id: str) -> FileResponse:
    row = _asset_row(asset_id)
    if row is None:
        raise HTTPException(404, "Image asset not found")
    path = Path(row["path"]).resolve()
    if path.parent != (RUNS_DIR / "assets").resolve() or not path.is_file():
        raise HTTPException(404, "Image asset not found")
    return FileResponse(path, media_type=row["content_type"])


@router.post("/datasets/import", status_code=status.HTTP_201_CREATED)
async def import_dataset(
    request: Request,
    name: str = Query(default="Imported dataset", max_length=120),
    modality: Literal["text", "image"] = Query(default="text"),
) -> dict[str, Any]:
    raw = await request.body()
    if len(raw) > 25 * 1024 * 1024:
        raise HTTPException(413, "Dataset file exceeds the 25 MB limit")
    items, embedded_name = _parse_dataset_body(raw, request.headers.get("content-type", ""))
    if embedded_name and name == "Imported dataset":
        name = str(embedded_name)[:120]
    if modality == "image":
        items = _resolve_image_names(items)
    checked = _validate_item_rows(items, modality)
    dataset_id = uuid4().hex
    _ensure_store()
    with _connect() as connection:
        connection.execute(
            "INSERT INTO datasets VALUES (?, ?, ?, ?, ?, ?)",
            (
                dataset_id,
                name,
                modality,
                len(checked),
                json.dumps(checked, ensure_ascii=False),
                _utcnow(),
            ),
        )
    return {
        "id": dataset_id,
        "name": name,
        "modality": modality,
        "item_count": len(checked),
        "numeric_answers": _all_numbers(checked),
        "items": checked[:5],
    }


@router.get("/datasets")
def list_datasets() -> list[dict[str, Any]]:
    _ensure_store()
    with _connect() as connection:
        rows = connection.execute(
            "SELECT id, name, modality, item_count, created_at FROM datasets "
            "WHERE modality != 'image_edit' ORDER BY created_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]


@router.get("/datasets/{dataset_id}")
def get_dataset(dataset_id: str) -> dict[str, Any]:
    _ensure_store()
    with _connect() as connection:
        row = connection.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Dataset not found")
    return {
        "id": row["id"],
        "name": row["name"],
        "modality": row["modality"],
        "item_count": row["item_count"],
        "items": json.loads(row["items_json"]),
        "created_at": row["created_at"],
    }


@router.post("/runs", status_code=status.HTTP_202_ACCEPTED)
def create_workbench_run(request: WorkbenchRunRequest) -> dict[str, Any]:
    _validate_endpoint(request.address)
    _ensure_store()
    with _connect() as connection:
        dataset = connection.execute(
            "SELECT modality, item_count FROM datasets WHERE id = ?",
            (request.dataset_id,),
        ).fetchone()
    if dataset is None or dataset["modality"] == "image_edit":
        raise HTTPException(404, "Dataset not found")
    run_id = uuid4().hex
    now = _utcnow()
    transform_count = (
        2
        if dataset["modality"] == "image" and request.image_transform != "none"
        else 1
    )
    total = dataset["item_count"] * request.runs * transform_count
    with _connect() as connection:
        connection.execute(
            """INSERT INTO runs
            (id, dataset_id, status, modality, model, endpoint, runs_per_item, temperature,
             image_transform, answer_mode, text_twists_json, total_records, completed_records,
             created_at, updated_at)
            VALUES (?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)""",
            (
                run_id,
                request.dataset_id,
                dataset["modality"],
                request.model,
                request.address,
                request.runs,
                request.temperature,
                request.image_transform,
                request.answer_mode,
                json.dumps(request.text_twists),
                total,
                now,
                now,
            ),
        )
    with _secrets_lock:
        _secrets[run_id] = request.api_key
    _event(
        run_id,
        "run.created",
        {"status": "pending", "total_records": total, "modality": dataset["modality"]},
    )
    _executor.submit(_execute_run, run_id)
    result = _run_row(run_id)
    assert result is not None
    return _run_response(result)


@router.get("/runs")
def list_workbench_runs() -> list[dict[str, Any]]:
    _ensure_store()
    with _connect() as connection:
        rows = connection.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
    return [_run_response(row) for row in rows]


@router.get("/runs/{run_id}")
def get_workbench_run(run_id: str) -> dict[str, Any]:
    row = _run_row(run_id)
    if row is None:
        raise HTTPException(404, "Run not found")
    return _run_response(row)


@router.get("/runs/{run_id}/records")
def get_workbench_records(
    run_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    if _run_row(run_id) is None:
        raise HTTPException(404, "Run not found")
    with _connect() as connection:
        total = connection.execute(
            "SELECT COUNT(*) FROM run_records WHERE run_id = ?", (run_id,)
        ).fetchone()[0]
        rows = connection.execute(
            """SELECT record_json FROM run_records WHERE run_id = ?
            ORDER BY seq LIMIT ? OFFSET ?""",
            (run_id, limit, offset),
        ).fetchall()
    return {
        "run_id": run_id,
        "total": total,
        "offset": offset,
        "limit": limit,
        "records": [json.loads(row["record_json"]) for row in rows],
    }


@router.get("/runs/{run_id}/events")
def get_workbench_events(
    run_id: str,
    after: int = Query(default=0, ge=0),
) -> list[dict[str, Any]]:
    if _run_row(run_id) is None:
        raise HTTPException(404, "Run not found")
    with _connect() as connection:
        rows = connection.execute(
            """SELECT seq, event_type, created_at, payload_json FROM run_events
            WHERE run_id = ? AND seq > ? ORDER BY seq""",
            (run_id, after),
        ).fetchall()
    return [
        {
            "id": row["seq"],
            "type": row["event_type"],
            "created_at": row["created_at"],
            **json.loads(row["payload_json"]),
        }
        for row in rows
    ]


@router.get("/runs/{run_id}/report")
def get_workbench_report(
    run_id: str,
    kind: Literal["html", "json"] = Query(default="html"),
) -> FileResponse:
    if _run_row(run_id) is None:
        raise HTTPException(404, "Run not found")
    path = (RUNS_DIR / run_id / f"report.{kind}").resolve()
    if path.parent != (RUNS_DIR / run_id).resolve() or not path.is_file():
        raise HTTPException(404, "Report is not available for this run")
    content_type = "text/html" if kind == "html" else "application/json"
    return FileResponse(path, media_type=content_type)


@router.get("/runs/{run_id}/stream")
def stream_workbench_events(run_id: str, request: Request) -> StreamingResponse:
    if _run_row(run_id) is None:
        raise HTTPException(404, "Run not found")
    try:
        last_id = max(
            0,
            int(request.headers.get("last-event-id", request.query_params.get("after", "0"))),
        )
    except ValueError as error:
        raise HTTPException(400, "Last-Event-ID must be a non-negative integer") from error

    def event_stream():
        nonlocal last_id
        heartbeat_at = time.monotonic()
        while True:
            row = _run_row(run_id)  # before the events, so the last ones are never missed
            for event in get_workbench_events(run_id, last_id):
                last_id = event["id"]
                yield (
                    f"id: {last_id}\nevent: {event['type']}\ndata: "
                    f"{json.dumps(event, ensure_ascii=False)}\n\n"
                )
            if row is None or row["status"] in {"completed", "failed"}:
                break
            if time.monotonic() - heartbeat_at >= 10:
                yield ": keep-alive\n\n"
                heartbeat_at = time.monotonic()
            time.sleep(0.5)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/runs/{run_id}/processed/{filename}")
def get_processed_image(run_id: str, filename: str) -> FileResponse:
    if not re.fullmatch(r"[A-Za-z0-9_-]+\.(?:png|jpg|webp)", filename):
        raise HTTPException(404, "Processed image not found")
    path = (RUNS_DIR / run_id / "processed" / filename).resolve()
    expected_parent = (RUNS_DIR / run_id / "processed").resolve()
    if path.parent != expected_parent or not path.is_file() or _run_row(run_id) is None:
        raise HTTPException(404, "Processed image not found")
    media_type = {"png": "image/png", "jpg": "image/jpeg", "webp": "image/webp"}[
        path.suffix[1:]
    ]
    return FileResponse(path, media_type=media_type)

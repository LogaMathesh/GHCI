"""HTTP API for serving GSM8K items and launching evaluation jobs."""
import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from fastapi.staticfiles import StaticFiles

from twisttest.runner.run import build_targets, main as run_main, read_jsonl, summarize_records
from app.image_editing import router as image_editing_router
from app.workbench import recover_interrupted_runs, router as workbench_router

ROOT = Path(__file__).resolve().parents[1]
ITEMS_FILE = ROOT / "data" / "items.jsonl"
VARIANTS_FILE = ROOT / "data" / "validated.jsonl"
RUNS_DIR = ROOT / "runs"
ADDRESS = os.environ.get("TWISTTEST_ADDRESS", "http://127.0.0.1:8080/v1")
MODEL = os.environ.get("TWISTTEST_MODEL", "qwen-local")
API_KEY = os.environ.get("OPENAI_API_KEY", "local")
logger = logging.getLogger(__name__)


class RunRequest(BaseModel):
    runs: int = Field(default=3, ge=1, le=20)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    include_variants: bool = False
    limit: int | None = Field(default=None, ge=1, le=5000)


class ItemPage(BaseModel):
    total: int
    offset: int
    limit: int
    items: list[dict[str, Any]]


class RunResponse(BaseModel):
    id: str
    status: Literal["pending", "running", "completed", "failed"]
    created_at: datetime
    updated_at: datetime
    completed_records: int
    total_records: int
    model: str
    runs: int
    temperature: float
    limit: int | None
    summary: dict[str, Any] | None = None
    error: str | None = None


class RecordsResponse(BaseModel):
    run_id: str
    total: int
    offset: int
    limit: int
    records: list[dict[str, Any]]


@dataclass
class RunJob:
    id: str
    status: Literal["pending", "running", "completed", "failed"]
    created_at: datetime
    updated_at: datetime
    total_records: int
    runs: int
    temperature: float
    limit: int | None
    include_variants: bool
    output_path: Path
    items_path: Path
    summary: dict[str, Any] | None = None
    error: str | None = None


app = FastAPI(
    title="GHCI Model Evaluation Workbench",
    version="2.0.0",
    description="Import text and image datasets, connect model endpoints, and follow evaluation runs.",
)
app.include_router(workbench_router)
app.include_router(image_editing_router)


@app.exception_handler(RequestValidationError)
async def explain_invalid_request(_request: Request, error: RequestValidationError) -> JSONResponse:
    """FastAPI's usual reply repeats the request body, which can hold API keys."""
    detail = [{name: entry[name] for name in ("type", "loc", "msg")} for entry in error.errors()]
    return JSONResponse({"detail": detail}, status_code=422)


_jobs: dict[str, RunJob] = {}
_jobs_lock = threading.Lock()
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gsm8k-run")


@app.on_event("startup")
def recover_workbench_runs() -> None:
    recover_interrupted_runs()


FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


def _read_items() -> list[dict[str, Any]]:
    try:
        return read_jsonl(ITEMS_FILE)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"GSM8K items file is missing: {ITEMS_FILE}",
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(error),
        ) from error


def _read_variants() -> list[dict[str, Any]]:
    try:
        return read_jsonl(VARIANTS_FILE)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Validated variants were requested but data/validated.jsonl is missing",
        ) from error


def _completed_count(job: RunJob) -> int:
    if not job.output_path.is_file():
        return 0
    with job.output_path.open(encoding="utf-8") as file:
        return sum(1 for line in file if line.endswith("\n") and line.strip())


def _response(job: RunJob) -> RunResponse:
    return RunResponse(
        id=job.id,
        status=job.status,
        created_at=job.created_at,
        updated_at=job.updated_at,
        completed_records=_completed_count(job),
        total_records=job.total_records,
        model=MODEL,
        runs=job.runs,
        temperature=job.temperature,
        limit=job.limit,
        summary=job.summary,
        error=job.error,
    )


def _set_job(run_id: str, **updates: Any) -> None:
    with _jobs_lock:
        job = _jobs[run_id]
        for key, value in updates.items():
            setattr(job, key, value)
        job.updated_at = datetime.now(timezone.utc)


def _execute_job(run_id: str) -> None:
    with _jobs_lock:
        job = _jobs[run_id]
        job.status = "running"
        job.updated_at = datetime.now(timezone.utc)

    try:
        arguments = [
            "--items", str(job.items_path),
            "--address", ADDRESS,
            "--model", MODEL,
            "--key", API_KEY,
            "--runs", str(job.runs),
            "--temperature", str(job.temperature),
            "--out", str(job.output_path),
        ]
        if job.include_variants:
            arguments.extend(["--variants", str(VARIANTS_FILE)])
        result = run_main(arguments)
        if result != 0:
            raise RuntimeError(f"Runner returned non-zero exit status: {result}")
        records = read_jsonl(job.output_path)
        _set_job(
            run_id,
            status="completed",
            summary=summarize_records(records),
        )
    except Exception as error:
        logger.exception("Evaluation job %s failed", run_id)
        _set_job(run_id, status="failed", error=str(error))


@app.get("/health")
def health() -> dict[str, Any]:
    items = _read_items()
    return {
        "status": "ok",
        "items_available": len(items),
        "model": MODEL,
        "address": ADDRESS,
    }


@app.get("/items", response_model=ItemPage)
def list_items(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
) -> ItemPage:
    items = _read_items()
    return ItemPage(
        total=len(items),
        offset=offset,
        limit=limit,
        items=items[offset:offset + limit],
    )


@app.get("/items/{item_id}", response_model=dict[str, Any])
def get_item(item_id: str) -> dict[str, Any]:
    for item in _read_items():
        if item.get("id") == item_id:
            return item
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Item not found")


@app.post("/runs", response_model=RunResponse, status_code=status.HTTP_202_ACCEPTED)
def create_run(request: RunRequest) -> RunResponse:
    all_items = _read_items()
    items = all_items[:request.limit] if request.limit is not None else all_items
    variants = _read_variants() if request.include_variants else []
    item_ids = {item["id"] for item in items}
    variants = [variant for variant in variants if variant.get("item_id") in item_ids]
    targets = build_targets(items, variants)
    if not targets:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="No items to run")

    now = datetime.now(timezone.utc)
    run_id = uuid4().hex
    run_directory = RUNS_DIR / run_id
    items_path = ITEMS_FILE
    if request.limit is not None:
        run_directory.mkdir(parents=True, exist_ok=True)
        items_path = run_directory / "items.jsonl"
        with items_path.open("w", encoding="utf-8", newline="\n") as file:
            for item in items:
                file.write(json.dumps(item, ensure_ascii=False) + "\n")
    job = RunJob(
        id=run_id,
        status="pending",
        created_at=now,
        updated_at=now,
        total_records=len(targets) * request.runs,
        runs=request.runs,
        temperature=request.temperature,
        limit=request.limit,
        include_variants=request.include_variants,
        output_path=run_directory / "records.jsonl",
        items_path=items_path,
    )
    with _jobs_lock:
        _jobs[run_id] = job
    _executor.submit(_execute_job, run_id)
    return _response(job)


@app.get("/runs/{run_id}", response_model=RunResponse)
def get_run(run_id: str) -> RunResponse:
    with _jobs_lock:
        job = _jobs.get(run_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")
    return _response(job)


@app.get("/runs/{run_id}/records", response_model=RecordsResponse)
def get_run_records(
    run_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
) -> RecordsResponse:
    with _jobs_lock:
        job = _jobs.get(run_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")
    if job.status in ("pending", "running"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Run records are available after the job finishes",
        )

    records = read_jsonl(job.output_path) if job.output_path.is_file() else []
    return RecordsResponse(
        run_id=run_id,
        total=len(records),
        offset=offset,
        limit=limit,
        records=records[offset:offset + limit],
    )


if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")

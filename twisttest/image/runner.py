"""Ask the model for every picture, several at a time, and remember each answer.

Every finished call is cached with its original time, so stopping and starting
again never pays for the same picture twice.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from twisttest.image.adapters import CallFailed, Edit
from twisttest.image.items import from_bytes, png_bytes


@dataclass(frozen=True)
class Job:
    record_id: str
    item_id: str
    variant_id: str | None
    kind: str  # "original" | "twisted"
    run: int
    request: str
    photo: bytes


def job_key(job: Job, settings: dict) -> str:
    payload = json.dumps([settings, job.request, hashlib.sha256(job.photo).hexdigest(), job.run],
                         sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def fetch(job: Job, settings: dict, cache: Path, call: Callable[[Job], Edit]) -> dict:
    """The answer to one job, from the cache or the model."""
    digest = job_key(job, settings)
    picture, info = cache / f"{digest}.png", cache / f"{digest}.json"
    if info.is_file():
        return {**json.loads(info.read_text(encoding="utf-8")), "cached": True}
    try:
        answer = call(job)
        image = None
        if answer.image is not None:
            try:
                image = png_bytes(from_bytes(answer.image))
            except (OSError, ValueError) as error:
                raise CallFailed("the reply is not a readable picture") from error
    except CallFailed as error:  # never cached, so the next start tries again
        return {"status": "call_failed", "note": str(error), "seconds": None, "retries": None,
                "usage": {}, "picture": None, "cached": False}
    result = {
        "status": "ok" if image else "no_picture", "note": answer.note,
        "seconds": round(answer.seconds, 3), "retries": answer.retries, "usage": answer.usage,
        "picture": picture.name if image else None,
    }
    if image:
        _write(picture, image)
    # Written last: its presence means the answer is complete.
    _write(info, json.dumps(result, ensure_ascii=False).encode("utf-8"))
    return {**result, "cached": False}


def run_jobs(jobs: list[Job], settings: dict, cache: Path, out_dir: Path,
             call: Callable[[Job], Edit], workers: int = 4,
             progress: Callable[[str], None] = print) -> list[dict]:
    """One row per job, in job order whatever the number of workers.

    Pictures are copied to out_dir/<record_id>.png. A SetupError stops everything.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, job, settings, cache, call) for job in jobs]
        try:
            for number, (job, future) in enumerate(zip(jobs, futures), start=1):
                result = future.result()
                if result["picture"]:
                    _write(out_dir / f"{job.record_id}.png", (cache / result["picture"]).read_bytes())
                rows.append({
                    "record_id": job.record_id, "item_id": job.item_id, "variant_id": job.variant_id,
                    "kind": job.kind, "run": job.run, "request_sent": job.request,
                    "status": result["status"], "note": result["note"],
                    "seconds": result["seconds"], "retries": result["retries"],
                    "usage": result["usage"],
                    "output": f"outputs/{job.record_id}.png" if result["picture"] else None,
                })
                took = "from cache" if result["cached"] else (
                    f"{result['seconds']:.1f}s" if result["seconds"] is not None else result["note"])
                progress(f"{number}/{len(jobs)} {job.record_id}: {result['status']} ({took})")
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return rows

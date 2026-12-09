"""Reading the JSON and JSONL files that the modules exchange."""

from __future__ import annotations

import json
from pathlib import Path


def read_json(path: str | Path) -> object:
    """Read a UTF-8 JSON file. Raises ValueError naming the file (and line) if it is empty or invalid."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except ValueError as error:  # bad UTF-8
        raise ValueError(f"{path}: invalid JSON: {error}") from error
    if not text.strip():
        raise ValueError(f"{path}: the file is empty")
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}, line {error.lineno}: invalid JSON: {error.msg}") from error


def read_jsonl(path: str | Path) -> list[dict]:
    """Read a UTF-8 JSONL file into a list of dicts. Blank lines are ignored.

    Raises ValueError naming the file and line number if a line is not a valid
    JSON object.
    """
    path = Path(path)
    rows: list[dict] = []
    with path.open("rb") as handle:
        for line_number, raw in enumerate(handle, start=1):
            try:
                # utf-8-sig on line 1 tolerates the BOM some Windows tools add.
                text = raw.decode("utf-8-sig" if line_number == 1 else "utf-8")
                if not text.strip():
                    continue
                row = json.loads(text)
            except ValueError as error:  # bad JSON or bad UTF-8
                raise ValueError(f"{path}, line {line_number}: invalid JSON: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(
                    f"{path}, line {line_number}: expected a JSON object, got {type(row).__name__}"
                )
            rows.append(row)
    return rows

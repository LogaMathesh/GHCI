"""Input, JSONL, and schema validation for Module 3 (Variant Validator)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


class ContractValidationError(ValueError):
    """Raised when a record does not match its expected data contract."""


class JSONLFormatError(ValueError):
    """Raised when a JSONL file contains a malformed line or non-object JSON."""


def _require_fields(data: Mapping[str, Any], required: tuple[str, ...], name: str) -> None:
    missing = [field for field in required if field not in data]
    if missing:
        raise ContractValidationError(
            f"{name} is missing required field(s): {', '.join(missing)}"
        )


def _require_str(data: Mapping[str, Any], field: str, name: str) -> str:
    value = data[field]
    if not isinstance(value, str):
        raise ContractValidationError(f"{name}.{field} must be a str, got {type(value).__name__}.")
    return value


def _require_bool(data: Mapping[str, Any], field: str, name: str) -> bool:
    value = data[field]
    if not isinstance(value, bool):
        raise ContractValidationError(f"{name}.{field} must be a bool, got {type(value).__name__}.")
    return value


def _require_strength(data: Mapping[str, Any], field: str, name: str) -> str | float:
    """Strength is a number (Module 2 writes floats such as 0.05 or 1.0) or a label string."""
    value = data[field]
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ContractValidationError(
            f"{name}.{field} must be a number or a str, got {type(value).__name__}."
        )
    return value


def _require_int(data: Mapping[str, Any], field: str, name: str) -> int:
    value = data[field]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractValidationError(f"{name}.{field} must be an int, got {type(value).__name__}.")
    return value


@dataclass(frozen=True)
class OriginalItem:
    item_id: str
    benchmark: str
    question: str
    answer: str
    _REQUIRED = ("item_id", "benchmark", "question", "answer")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OriginalItem:
        _require_fields(data, cls._REQUIRED, cls.__name__)
        return cls(
            item_id=_require_str(data, "item_id", cls.__name__),
            benchmark=_require_str(data, "benchmark", cls.__name__),
            question=_require_str(data, "question", cls.__name__),
            answer=_require_str(data, "answer", cls.__name__),
        )


@dataclass(frozen=True)
class Variant:
    variant_id: str
    item_id: str
    twist: str
    family: str
    strength: str | float
    seed: int
    control: bool
    question: str
    answer: str
    answer_changed: bool
    _REQUIRED = (
        "variant_id", "item_id", "twist", "family", "strength",
        "seed", "control", "question", "answer", "answer_changed",
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Variant:
        _require_fields(data, cls._REQUIRED, cls.__name__)
        return cls(
            variant_id=_require_str(data, "variant_id", cls.__name__),
            item_id=_require_str(data, "item_id", cls.__name__),
            twist=_require_str(data, "twist", cls.__name__),
            family=_require_str(data, "family", cls.__name__),
            strength=_require_strength(data, "strength", cls.__name__),
            seed=_require_int(data, "seed", cls.__name__),
            control=_require_bool(data, "control", cls.__name__),
            question=_require_str(data, "question", cls.__name__),
            answer=_require_str(data, "answer", cls.__name__),
            answer_changed=_require_bool(data, "answer_changed", cls.__name__),
        )


@dataclass(frozen=True)
class ValidatedVariant:
    variant_id: str
    item_id: str
    twist: str
    family: str
    strength: str | float
    seed: int
    control: bool
    question: str
    answer: str
    answer_changed: bool
    validator_status: str
    validator_notes: str
    _REQUIRED = Variant._REQUIRED + ("validator_status", "validator_notes")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ValidatedVariant:
        _require_fields(data, cls._REQUIRED, cls.__name__)
        return cls(
            variant_id=_require_str(data, "variant_id", cls.__name__),
            item_id=_require_str(data, "item_id", cls.__name__),
            twist=_require_str(data, "twist", cls.__name__),
            family=_require_str(data, "family", cls.__name__),
            strength=_require_strength(data, "strength", cls.__name__),
            seed=_require_int(data, "seed", cls.__name__),
            control=_require_bool(data, "control", cls.__name__),
            question=_require_str(data, "question", cls.__name__),
            answer=_require_str(data, "answer", cls.__name__),
            answer_changed=_require_bool(data, "answer_changed", cls.__name__),
            validator_status=_require_str(data, "validator_status", cls.__name__),
            validator_notes=_require_str(data, "validator_notes", cls.__name__),
        )


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {file_path}")
    records: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise JSONLFormatError(
                    f"Malformed JSON in {file_path} at line {line_number}: {exc.msg}"
                ) from exc
            if not isinstance(parsed, dict):
                raise JSONLFormatError(
                    f"Expected a JSON object in {file_path} at line {line_number}, "
                    f"got {type(parsed).__name__}."
                )
            records.append(parsed)
    return records


def write_jsonl(
    path: str | Path,
    records: Iterable[dict[str, Any]],
    *,
    append: bool = False,
) -> int:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    count = 0
    with file_path.open(mode, encoding="utf-8") as handle:
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise TypeError(
                    f"Record at index {index} must be a dict, got {type(record).__name__}."
                )
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


@dataclass(frozen=True)
class RawVariantRecord:
    """A single line read from the variants JSONL file, valid or invalid."""

    line_number: int
    raw_data: dict[str, Any] | None
    variant: Variant | None
    error: str | None = None
    is_duplicate: bool = False


def load_original_items(path: str | Path) -> dict[str, OriginalItem]:
    """Load original items from JSONL into a lookup dictionary keyed by ``item_id``."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Original items file not found: {file_path}")

    items: dict[str, OriginalItem] = {}
    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parsed = json.loads(stripped)
            if not isinstance(parsed, dict):
                raise ContractValidationError(
                    f"Expected JSON object in {file_path} at line {line_number}"
                )
            item = OriginalItem.from_dict(parsed)
            items[item.item_id] = item
    return items


def read_variants_with_errors(path: str | Path) -> list[RawVariantRecord]:
    """Read a variants JSONL file without silently discarding invalid lines.

    Every non-empty line produces a ``RawVariantRecord``. Malformed JSON,
    non-object JSON, missing/invalid ``Variant`` fields, and duplicate
    ``variant_id`` values are recorded with explicit error messages.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Variants file not found: {file_path}")

    records: list[RawVariantRecord] = []
    seen_variant_ids: set[str] = set()

    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue

            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                records.append(
                    RawVariantRecord(
                        line_number=line_number,
                        raw_data=None,
                        variant=None,
                        error=f"Invalid JSONL record at line {line_number}: {exc.msg}",
                    )
                )
                continue

            if not isinstance(parsed, dict):
                records.append(
                    RawVariantRecord(
                        line_number=line_number,
                        raw_data=None,
                        variant=None,
                        error=(
                            f"Invalid JSONL record at line {line_number}: "
                            f"expected JSON object, got {type(parsed).__name__}."
                        ),
                    )
                )
                continue

            try:
                variant = Variant.from_dict(parsed)
            except ContractValidationError as exc:
                records.append(
                    RawVariantRecord(
                        line_number=line_number,
                        raw_data=parsed,
                        variant=None,
                        error=f"Schema validation error at line {line_number}: {exc}",
                    )
                )
                continue

            if variant.variant_id in seen_variant_ids:
                records.append(
                    RawVariantRecord(
                        line_number=line_number,
                        raw_data=parsed,
                        variant=variant,
                        error=f"Duplicate variant_id '{variant.variant_id}' at line {line_number}.",
                        is_duplicate=True,
                    )
                )
                continue

            seen_variant_ids.add(variant.variant_id)
            records.append(
                RawVariantRecord(
                    line_number=line_number,
                    raw_data=parsed,
                    variant=variant,
                    error=None,
                )
            )

    return records


def safe_get_str(data: Mapping[str, Any] | None, key: str, default: str = "") -> str:
    """Safely extract a string field from raw data for error reporting."""
    if data is None:
        return default
    val = data.get(key)
    return val if isinstance(val, str) else default

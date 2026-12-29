"""Check the files the modules exchange and say in plain words what is wrong.

    python tools/check_files.py --run-dir runs/sample

Every line is read and every problem is reported, grouped by file and named for
the module that owns it. Exit code 0 means no errors, 1 means errors (with
--strict also warnings), and 2 means a file that was asked for does not exist.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path

# Run as a script, Python looks for imports in tools/, not in the project folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from twisttest.analysis.io import read_json  # noqa: E402
from twisttest.analysis.stats import STRESS_TEST, is_control  # noqa: E402
from twisttest.report.build import STATUSES, check_manifest, claimed_accuracy  # noqa: E402

ERROR, WARNING = "ERROR", "WARNING"
RECORDS, VALIDATED, ITEMS = "records.jsonl", "validated.jsonl", "items.jsonl"
VARIANTS, MANIFEST = "variants.jsonl", "run_manifest.json"
SUMMARY, HANDCHECK = "validator_summary.json", "handcheck.jsonl"
CROSS = "cross-file checks"
OWNERS = {  # also the order of the output
    RECORDS: "Module 1",
    ITEMS: "Module 1",
    VARIANTS: "Module 2",
    VALIDATED: "Module 3",
    SUMMARY: "Module 3",
    HANDCHECK: "Module 3",
    MANIFEST: "Integration",
    CROSS: "Integration",
}
FILE_NAMES = tuple(name for name in OWNERS if name != CROSS)

MAX_EXAMPLES = 5
# Families of the shared contract, whose file format has no category field.
CONTRACT_FAMILIES = ("safe", "recomputed", "llm")

# When Module 4 cannot build the report: any error in these files ...
BLOCKING_FILES = (RECORDS, VALIDATED, CROSS, SUMMARY, HANDCHECK)
# ... or one of these errors in the other files.
BLOCKING_CODES = {
    *(
        (name, code)
        for name in (ITEMS, MANIFEST)
        for code in ("wrong_encoding", "invalid_json", "not_object")
    ),
    (ITEMS, "missing_item_id"),
    (ITEMS, "bad_item_id"),
    (MANIFEST, "bad_claimed_accuracy"),
    (ITEMS, "empty_file"),
}
# Files the report reads as rows: when one is there but empty, Module 4 stops.
EMPTY_STOPS_REPORT = (RECORDS, VALIDATED, ITEMS, HANDCHECK)


@dataclass(frozen=True)
class Problem:
    severity: str  # ERROR or WARNING
    file: str  # the standard file name, or CROSS
    code: str
    message: str
    count: int  # how many lines, ids or groups have the problem
    example_lines: tuple[int, ...] = ()

    @property
    def owner(self) -> str:
        return OWNERS[self.file]


class _Found:
    """Collects problems, merging those of the same kind into one."""

    def __init__(self) -> None:
        self.problems: list[Problem] = []
        self._lines: dict[tuple, tuple[str, list[int]]] = {}

    def line(self, severity: str, file: str, code: str, line: int, text: str, kind: str = "") -> None:
        """One line with a problem. text continues "12 lines ..." and starts with "have".

        Lines with the same code and kind become one problem, worded as the first of them.
        """
        self._lines.setdefault((severity, file, code, kind), (text, []))[1].append(line)

    def whole(
        self,
        severity: str,
        file: str,
        code: str,
        message: str,
        count: int = 1,
        lines: list[int] | None = None,
        lines_in: str = "",
    ) -> None:
        """A problem that is not simply a number of bad lines."""
        examples = tuple(sorted(lines or ())[:MAX_EXAMPLES])
        if examples:
            message += f" First lines{f' in {lines_in}' if lines_in else ''}: {_join(examples)}."
        self.problems.append(Problem(severity, file, code, message, count, examples))

    def finish(self) -> list[Problem]:
        for (severity, file, code, _), (text, lines) in self._lines.items():
            if len(lines) == 1:
                text = "has" + text.removeprefix("have")
            self.whole(severity, file, code, f"{_number(len(lines), 'line')} {text}", len(lines), lines)
        self._lines.clear()
        order = list(OWNERS)
        # A stable sort: within a group, problems stay in the order they were found.
        return sorted(self.problems, key=lambda p: (order.index(p.file), p.severity != ERROR))


# --- wording ----------------------------------------------------------------


def _join(values: object) -> str:
    return ", ".join(str(value) for value in values)


def _number(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _show(value: object) -> str:
    """A value as it looks in the file, shortened, in characters any console can print."""
    text = json.dumps(value)
    return text if len(text) <= 120 else text[:117] + "..."


def _type_name(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):  # before int, because a bool is also an int
        return "true/false value"
    if isinstance(value, (int, float)):
        return "number"
    return {str: "string", list: "list"}.get(type(value), "object")


def _a_type(value: object) -> str:
    """For example: a string ("true")."""
    name = _type_name(value)
    if name == "null":
        return name
    return f"{'an' if name == 'object' else 'a'} {name} ({_show(value)})"


# --- reading ----------------------------------------------------------------


def _readable(path: Path, file: str, found: _Found) -> bool:
    with path.open("rb") as handle:
        start = handle.read(2)
    if start in (b"\xff\xfe", b"\xfe\xff"):
        found.whole(
            ERROR,
            file,
            "wrong_encoding",
            "the file is saved as UTF-16, so it cannot be read. Save it as UTF-8. (In Windows "
            "PowerShell, > can write UTF-16; write the file from Python instead.)",
        )
        return False
    return True


def _read_rows(path: Path, file: str, found: _Found) -> Iterator[tuple[int, dict]]:
    """(line number, object) for each good line; bad lines are reported. Accepts
    what analysis.io.read_jsonl() accepts: a BOM and blank lines are fine."""
    if not _readable(path, file, found):
        return
    empty = True
    with path.open("rb") as handle:
        for number, raw in enumerate(handle, start=1):
            try:
                text = raw.decode("utf-8-sig" if number == 1 else "utf-8")
                if not text.strip():
                    continue
                empty = False
                row = json.loads(text)
            except (ValueError, RecursionError):  # bad JSON or bad UTF-8
                empty = False
                found.line(
                    ERROR,
                    file,
                    "invalid_json",
                    number,
                    "have invalid JSON. Write one complete JSON object per line, in UTF-8, for "
                    "example with json.dumps(row).",
                )
                continue
            if not isinstance(row, dict):
                found.line(
                    ERROR,
                    file,
                    "not_object",
                    number,
                    f"have {_a_type(row)} instead of a JSON object. Every line must look like "
                    '{"name": value, ...}.',
                )
                continue
            yield number, row
    if empty and file in EMPTY_STOPS_REPORT:
        found.whole(
            ERROR, file, "empty_file",
            "the file has no lines. Module 4 stops on an empty file. Check that it was written.",
        )
    elif empty:
        found.whole(WARNING, file, "empty_file", "the file has no lines. Check that it was written.")


def _read_object(path: Path, file: str, found: _Found) -> object:
    """The content of a JSON file, or None if it is invalid (which is reported)."""
    if not _readable(path, file, found):
        return None
    try:
        return read_json(path)
    except (ValueError, RecursionError) as error:
        line = getattr(error.__cause__, "lineno", None)
        found.whole(
            ERROR,
            file,
            "invalid_json",
            "the file is not valid JSON. Look for a missing comma, quote or bracket, or write it "
            "with json.dumps().",
            lines=[line] if line else None,
        )
        return None


# --- checks shared by several files -----------------------------------------


def _is_text(value: object) -> bool:
    return isinstance(value, str) and value != ""


def _check_missing(
    row: dict, fields: tuple[str, ...], severity: str, file: str, line: int, found: _Found
) -> None:
    for field in fields:
        if field not in row:
            found.line(
                severity, file, f"missing_{field}", line, f"have no {field} field. Add it to every line."
            )


def _check_text(row: dict, fields: tuple[str, ...], file: str, line: int, found: _Found) -> None:
    for field in fields:
        if field in row and not _is_text(row[field]):
            found.line(
                ERROR,
                file,
                f"bad_{field}",
                line,
                f"have {field} as {_a_type(row[field])}. Use text in quotes that is not empty.",
                _type_name(row[field]),
            )


def _check_variant_row(row: dict, file: str, line: int, found: _Found) -> None:
    """What variants.jsonl and validated.jsonl have in common, apart from duplicates."""
    _check_text(row, ("variant_id", "item_id", "twist"), file, line, found)
    strength = row.get("strength", "")
    if "strength" in row and not _is_text(strength) and _type_name(strength) != "number":
        found.line(
            ERROR,
            file,
            "bad_strength",
            line,
            f"have strength as {_a_type(strength)}. Use a number such as 0.1, or \"low\", "
            '"medium" or "high".',
            _type_name(strength),
        )
    if "control" in row and not isinstance(row["control"], bool):
        found.line(
            ERROR,
            file,
            "bad_control",
            line,
            f"have control as {_a_type(row['control'])}. Use true or false without quotes.",
            _type_name(row["control"]),
        )
    for field in ("family", "category"):
        if row.get(field) is not None:
            _check_text(row, (field,), file, line, found)

    _check_missing(row, ("family",), WARNING, file, line, found)
    if row.get("family") not in CONTRACT_FAMILIES:
        _check_missing(row, ("category",), WARNING, file, line, found)
    if row.get("control") is True and row.get("family") == STRESS_TEST:
        found.line(
            WARNING,
            file,
            "stress_test_control",
            line,
            "have control true on a stress test. Stress tests are not controls; Module 4 treats them "
            "as normal twists. Set control to false.",
        )


def _check_duplicate(seen: dict, key: object, file: str, line: int, found: _Found) -> bool:
    """Report a repeated id; otherwise the caller stores the new one."""
    if key not in seen:
        return False
    field = "item_id" if file == ITEMS else "variant_id"
    found.line(
        ERROR,
        file,
        f"duplicate_{field}",
        line,
        f"have a {field} that an earlier line already used (for example {_show(key)}). Keep one "
        f"line per {field}.",
    )
    return True


# --- one function per file --------------------------------------------------


@dataclass
class _Records:
    originals: dict[tuple[str, int], int]  # (item_id, run) -> line
    twisted: dict[tuple[str, int], tuple[object, int]]  # (variant_id, run) -> (item_id, line)


def _check_records(path: Path, found: _Found) -> _Records:
    def error(code: str, line: int, text: str, kind: str = "") -> None:
        found.line(ERROR, RECORDS, code, line, text, kind)

    result = _Records({}, {})
    models: dict[str, int] = {}
    runs: set[int] = set()
    twisted_items: list[tuple[str, int, int]] = []  # (item_id, run, line)
    for line, row in _read_rows(path, RECORDS, found):
        _check_missing(row, ("item_id", "kind", "model", "run", "correct"), ERROR, RECORDS, line, found)
        _check_missing(
            row,
            ("record_id", "model_output", "extracted_answer", "failure_type"),
            WARNING,
            RECORDS,
            line,
            found,
        )
        _check_text(row, ("item_id", "model"), RECORDS, line, found)
        item_id, kind, variant_id, run = (row.get(f) for f in ("item_id", "kind", "variant_id", "run"))
        if _is_text(row.get("model")):
            models.setdefault(row["model"], line)

        if "kind" in row and kind not in ("original", "twisted"):
            error("bad_kind", line, f'have an unknown kind (for example {_show(kind)}). Use "original" or "twisted".')
        if kind == "original" and variant_id is not None:
            error(
                "original_with_variant_id",
                line,
                f'have kind "original" but a variant_id (for example {_show(variant_id)}). Use null for original '
                'questions, or set kind to "twisted".',
            )
        if kind == "twisted" and not _is_text(variant_id):
            error(
                "twisted_without_variant_id",
                line,
                'have kind "twisted" but no usable variant_id. Copy the variant_id of the twisted '
                "question from validated.jsonl.",
            )

        run_ok = isinstance(run, int) and not isinstance(run, bool) and run >= 1
        if run_ok:
            runs.add(run)
        elif "run" in row:
            error(
                "bad_run",
                line,
                f"have run as {_a_type(run)}. Use a whole number from 1 up, without quotes or a "
                "decimal point.",
                _type_name(run),
            )

        correct = row.get("correct")
        if correct is not None and not isinstance(correct, bool):
            fix, group = "Use true, false or null without quotes.", _type_name(correct)
            if isinstance(correct, str) and correct.strip().lower() in ("true", "false", "null"):
                group = correct.strip().lower()
                fix = f"Use {group} without quotes."
            error("bad_correct", line, f"have correct as {_a_type(correct)}. {fix}", group)
        elif "correct" in row and "extracted_answer" in row:
            if correct is None and row["extracted_answer"] is not None:
                found.line(
                    WARNING,
                    RECORDS,
                    "answer_without_correct",
                    line,
                    "have correct null although extracted_answer has a value. Score the answer as "
                    "true or false, or set extracted_answer to null.",
                )
            elif correct is not None and row["extracted_answer"] is None:
                found.line(
                    WARNING,
                    RECORDS,
                    "correct_without_answer",
                    line,
                    "have correct true or false although extracted_answer is null. When no answer "
                    "could be read, correct must be null, not false.",
                )

        if not run_ok:
            continue
        if kind == "original" and _is_text(item_id):
            if (item_id, run) in result.originals:
                error(
                    "duplicate_original",
                    line,
                    f"have an original answer that is already there for the same item_id and run (for "
                    f"example {_show(item_id)}, run {run}). Keep one, or give the repeat its own run "
                    "number.",
                )
            else:
                result.originals[item_id, run] = line
        if kind == "twisted" and _is_text(item_id):
            twisted_items.append((item_id, run, line))
        if kind == "twisted" and _is_text(variant_id):
            if (variant_id, run) in result.twisted:
                error(
                    "duplicate_twisted",
                    line,
                    f"have a twisted answer that is already there for the same variant_id and run (for "
                    f"example {_show(variant_id)}, run {run}). Keep one, or give the repeat its own "
                    "run number.",
                )
            else:
                result.twisted[variant_id, run] = (item_id, line)

    if len(models) > 1:
        found.whole(
            ERROR,
            RECORDS,
            "several_models",
            f"the file mixes {len(models)} models: "
            f"{_join(_show(model) for model in list(models)[:MAX_EXAMPLES])}. Module 4 stops on this. Write one file per model.",
            len(models),
            list(models.values()),
        )
    if runs and (min(runs) != 1 or max(runs) != len(runs)):
        found.whole(
            WARNING,
            RECORDS,
            "run_numbers",
            f"the run numbers do not count up from 1 without gaps. Found: "
            f"{_join(sorted(runs)[:10])}{', ...' if len(runs) > 10 else ''}. Check that no run is "
            "missing, and number them 1, 2, 3.",
        )
    for item_id, run, line in twisted_items:
        if (item_id, run) not in result.originals:
            found.line(
                WARNING,
                RECORDS,
                "twisted_without_original",
                line,
                "have a twisted answer but there is no original answer for the same item_id and run, "
                "so Module 4 cannot use it. Ask the original question in that run too.",
            )
    return result


def _status_hint(value: object) -> str | None:
    """The status a wrong value was probably meant to be. The first letter must
    agree, so that "verified" does not suggest "unverified"."""
    if not isinstance(value, str) or not value.strip():
        return None
    word = value.strip().lower()
    close = get_close_matches(word, [s for s in STATUSES if s[0] == word[0]], n=1, cutoff=0.7)
    return close[0] if close else None


def _check_validated(path: Path, found: _Found) -> dict[str, tuple[object, object, int]]:
    """Returns variant_id -> (item_id, validator_status, line)."""
    variants: dict[str, tuple[object, object, int]] = {}
    bad_statuses: dict[str, object] = {}
    bad_status_lines: list[int] = []
    n_passed = n_controls = 0
    # (twist, strength) -> {(control flag, real control): first line}
    groups: dict[tuple[str, str], dict[tuple[bool, bool], int]] = {}
    for line, row in _read_rows(path, VALIDATED, found):
        required = ("variant_id", "item_id", "twist", "strength", "control", "validator_status")
        optional = ("question", "answer", "answer_changed", "seed", "validator_notes")
        _check_missing(row, required, ERROR, VALIDATED, line, found)
        _check_missing(row, optional, WARNING, VALIDATED, line, found)
        _check_variant_row(row, VALIDATED, line, found)

        status = row.get("validator_status")
        if status == "passed":
            n_passed += 1
        if "validator_status" in row and status not in STATUSES:
            bad_statuses.setdefault(_show(status), status)
            bad_status_lines.append(line)
        if row.get("answer_changed") is True and status != "rejected":
            found.line(
                WARNING,
                VALIDATED,
                "answer_changed",
                line,
                "have answer_changed true and a status other than rejected. A twist must not change the answer: "
                "reject the line, or correct answer_changed.",
            )

        if isinstance(row.get("control"), bool):
            real = is_control(row)
            n_controls += real
            if _is_text(row.get("twist")) and "strength" in row:
                group = groups.setdefault((row["twist"], str(row["strength"])), {})
                group.setdefault((row["control"], real), line)

        variant_id = row.get("variant_id")
        if _is_text(variant_id) and not _check_duplicate(variants, variant_id, VALIDATED, line, found):
            variants[variant_id] = (row.get("item_id"), status, line)

    if bad_status_lines:
        shown = list(bad_statuses)[:MAX_EXAMPLES]
        more = f" and {len(bad_statuses) - len(shown)} more" if len(bad_statuses) > len(shown) else ""
        hints = [
            f" Did you mean {_show(hint)} instead of {text}?"
            for text in shown
            if (hint := _status_hint(bad_statuses[text]))
        ]
        count = len(bad_status_lines)
        found.whole(
            ERROR,
            VALIDATED,
            "bad_status",
            f"{_number(count, 'line')} {'has' if count == 1 else 'have'} an unknown validator_status. "
            f"Values seen: {_join(shown)}{more}. Use one of: {_join(STATUSES)}.{''.join(hints)}",
            count,
            bad_status_lines,
        )
    for severity, code, part, effect in (
        (ERROR, "mixed_control", 1, "Module 4 stops on this."),
        (WARNING, "mixed_control_flag", 0, "Module 4 treats them all as normal twists."),
    ):
        mixed = {
            key: group
            for key, group in groups.items()
            if len({flags[part] for flags in group}) > 1
            and (code == "mixed_control" or len({real for _, real in group}) == 1)
        }
        if mixed:
            names = _join(f"{_show(twist)} {_show(s)}" for twist, s in list(mixed)[:MAX_EXAMPLES])
            found.whole(
                severity,
                VALIDATED,
                code,
                f"{_number(len(mixed), 'twist and strength group')} mixing controls with "
                f"non-controls: {names}. {effect} Give every line of one twist and strength the same "
                "control, family and category.",
                len(mixed),
                [line for group in mixed.values() for line in group.values()],
            )
    if not n_controls:
        found.whole(
            WARNING,
            VALIDATED,
            "no_controls",
            "no harmless controls in this run. Add a twist that must change nothing, such as spacing, "
            "with control true.",
        )
    if not n_passed:
        found.whole(
            WARNING,
            VALIDATED,
            "none_passed",
            'no line has validator_status "passed". Module 4 uses only those, so the report will have '
            "no twist results.",
        )
    return variants


def _check_variants(path: Path, found: _Found) -> dict[str, int]:
    """Returns variant_id -> line."""
    variants: dict[str, int] = {}
    for line, row in _read_rows(path, VARIANTS, found):
        required = ("variant_id", "item_id", "twist", "strength", "control", "question", "answer")
        _check_missing(row, required, ERROR, VARIANTS, line, found)
        _check_variant_row(row, VARIANTS, line, found)
        if row.get("answer_changed") is True:
            found.line(
                WARNING,
                VARIANTS,
                "answer_changed",
                line,
                "have answer_changed true. A harmless twist must keep the answer; check these "
                "questions.",
            )
        variant_id = row.get("variant_id")
        if _is_text(variant_id) and not _check_duplicate(variants, variant_id, VARIANTS, line, found):
            variants[variant_id] = line
    return variants


def _check_items(path: Path, found: _Found) -> set[str]:
    """Returns the item_ids."""
    items: dict[str, int] = {}
    for line, row in _read_rows(path, ITEMS, found):
        _check_missing(row, ("item_id", "question", "answer"), ERROR, ITEMS, line, found)
        _check_missing(row, ("benchmark",), WARNING, ITEMS, line, found)
        _check_text(row, ("item_id",), ITEMS, line, found)
        item_id = row.get("item_id")
        if _is_text(item_id) and not _check_duplicate(items, item_id, ITEMS, line, found):
            items[item_id] = line
    return set(items)


def _check_manifest_file(path: Path, paths: dict[str, Path], found: _Found) -> None:
    n_before = len(found.problems)
    manifest = _read_object(path, MANIFEST, found)
    if len(found.problems) > n_before:
        return
    if not isinstance(manifest, dict):
        found.whole(
            ERROR,
            MANIFEST,
            "not_object",
            f'the file holds {_a_type(manifest)}. It must be one JSON object: {{"model": ..., ...}}.',
        )
        return

    try:
        claimed_accuracy(manifest, path)
    except ValueError:
        value = manifest["claimed_accuracy"]
        fix = "Use a fraction from 0 to 1, such as 0.7, or null."
        if _type_name(value) == "number" and 1 < value <= 100:
            fix = f"It must be a fraction from 0 to 1: write {value / 100:g}, not {_show(value)}."
        found.whole(
            ERROR, MANIFEST, "bad_claimed_accuracy", f"claimed_accuracy is {_show(value)}. {fix}"
        )
    for field in ("model", "benchmark"):
        if not manifest.get(field):
            found.whole(WARNING, MANIFEST, f"missing_{field}", f"there is no {field}. Add its name.")

    hashes = manifest.get("files")
    if not isinstance(hashes, dict) or not hashes:
        found.whole(
            WARNING,
            MANIFEST,
            "no_hashes",
            "there are no file hashes, so nobody can tell whether the files belong to one run. Add "
            '"files": {"records.jsonl": "<sha256>", ...}.',
        )
        return
    named = {name: paths.get(name, path.parent / name) for name in hashes}
    missing = [name for name, file in named.items() if not file.is_file()]
    check = check_manifest(manifest, True, {n: f for n, f in named.items() if n not in missing})
    for severity, code, names, text in (
        (
            ERROR,
            "hash_mismatch",
            check["mismatched"],
            "changed after the manifest was written, or from another run: {}. Use the files of one run, "
            "or write the manifest again as the last step.",
        ),
        (
            WARNING,
            "unusable_hash",
            check["unverified"],
            "without a usable hash: {}. Use the sha256 in hex, at least its first 12 characters.",
        ),
        (
            WARNING,
            "named_file_missing",
            missing,
            "named in the manifest but not found: {}. Add the file or remove its name.",
        ),
    ):
        if names:
            found.whole(
                severity,
                MANIFEST,
                code,
                f"{_number(len(names), 'file')} {text.format(_join(_show(n) for n in names))}",
                len(names),
            )


# --- checks between files ---------------------------------------------------


def _similar_id(item_id: object, validated: dict, used: set[str]) -> str:
    """A validated id to show beside an unknown one: best of the same item and without a record."""
    if not validated:
        return "(the file has none)"
    same_item = [v for v, (item, _, _) in validated.items() if item == item_id]
    unused = [v for v in same_item if v not in used]
    return _show((unused or same_item or list(validated))[0])


def _check_records_with_validated(records: _Records, validated: dict, found: _Found) -> None:
    used = {variant_id for variant_id, _ in records.twisted}
    unknown: dict[str, tuple[object, int]] = {}
    mismatched: list[tuple[str, object, object, int]] = []
    for (variant_id, _), (item_id, line) in records.twisted.items():
        if variant_id not in validated:
            unknown.setdefault(variant_id, (item_id, line))
        elif _is_text(item_id) and _is_text(validated[variant_id][0]):
            if item_id != validated[variant_id][0]:
                mismatched.append((variant_id, item_id, validated[variant_id][0], line))
    if unknown:
        variant_id, (item_id, _) = next(iter(unknown.items()))
        found.whole(
            ERROR,
            CROSS,
            "unknown_variant",
            f"{_number(len(unknown), 'variant_id')} in records.jsonl but not in validated.jsonl. Compare "
            f"one from each file: records.jsonl has {_show(variant_id)}, validated.jsonl has "
            f"{_similar_id(item_id, validated, used)}. Both files must use the same ids from the same run.",
            len(unknown),
            [line for _, line in unknown.values()],
            RECORDS,
        )
    if mismatched:
        variant_id, in_records, in_validated, _ = mismatched[0]
        found.whole(
            ERROR,
            CROSS,
            "item_id_mismatch",
            f"{_number(len(mismatched), 'twisted record')} with a different item_id than the same "
            f"variant_id in validated.jsonl. For example {_show(variant_id)}: records.jsonl has "
            f"{_show(in_records)}, validated.jsonl has {_show(in_validated)}. Copy item_id from "
            "validated.jsonl.",
            len(mismatched),
            [line for *_, line in mismatched],
            RECORDS,
        )

    passed = {v: line for v, (_, status, line) in validated.items() if status == "passed"}
    unasked = [line for variant_id, line in passed.items() if variant_id not in used]
    if unasked:
        found.whole(
            WARNING,
            CROSS,
            "passed_without_record",
            f"{_number(len(unasked), 'passed variant')} in validated.jsonl without any twisted record. "
            "Ask the model these questions too, or the results cover fewer questions.",
            len(unasked),
            unasked,
            VALIDATED,
        )
    for run in sorted({run for _, run in records.twisted}):
        n_done = sum((variant_id, run) in records.twisted for variant_id in passed)
        if n_done < len(passed):
            # Rounded down, so that an incomplete run never shows as 100%.
            share = n_done * 1000 // len(passed) / 10
            found.whole(
                WARNING,
                CROSS,
                "incomplete_run",
                f"twisted run {run} has a record for {share}% of the passed variants ({n_done} of "
                f"{len(passed)}). Finish the run, or tell the team it is partial.",
                len(passed) - n_done,
            )


def _check_against_items(
    ids: dict[object, int], items: set[str], file: str, code: str, found: _Found
) -> None:
    missing = {item_id: line for item_id, line in ids.items() if item_id not in items}
    if missing:
        found.whole(
            WARNING,
            CROSS,
            code,
            f"{_number(len(missing), 'item_id')} in {file} but not in items.jsonl, for example "
            f"{_show(next(iter(missing)))}. Use the items.jsonl of the same run.",
            len(missing),
            list(missing.values()),
            file,
        )


def check_run(paths: dict[str, Path]) -> list[Problem]:
    """Check the given files and return every problem, in output order.

    paths maps standard file names (FILE_NAMES) to existing files.
    """
    found = _Found()
    records = _check_records(paths[RECORDS], found) if RECORDS in paths else None
    items = _check_items(paths[ITEMS], found) if ITEMS in paths else None
    variants = _check_variants(paths[VARIANTS], found) if VARIANTS in paths else None
    validated = _check_validated(paths[VALIDATED], found) if VALIDATED in paths else None
    if SUMMARY in paths:
        _read_object(paths[SUMMARY], SUMMARY, found)
    if HANDCHECK in paths:
        for _ in _read_rows(paths[HANDCHECK], HANDCHECK, found):
            pass
    if MANIFEST in paths:
        _check_manifest_file(paths[MANIFEST], paths, found)

    # A file that could not be read at all would make every id look missing.
    unreadable = {p.file for p in found.problems if p.code == "wrong_encoding"}
    records = None if RECORDS in unreadable else records
    validated = None if VALIDATED in unreadable else validated
    items = None if ITEMS in unreadable else items

    if records is not None and validated is not None:
        _check_records_with_validated(records, validated, found)
    if variants is not None and validated is not None:
        lines = [line for variant_id, line in variants.items() if variant_id not in validated]
        if lines:
            found.whole(
                WARNING,
                CROSS,
                "variant_not_validated",
                f"{_number(len(lines), 'variant')} in variants.jsonl but not in validated.jsonl. "
                "Module 3 must give every variant a line, also the rejected ones.",
                len(lines),
                lines,
                VARIANTS,
            )
    if items is not None and records is not None:
        ids: dict[object, int] = {}
        for (item_id, _), line in records.originals.items():
            ids.setdefault(item_id, line)
        _check_against_items(ids, items, RECORDS, "record_item_unknown", found)
    if items is not None and validated is not None:
        ids = {}
        for item_id, _, line in validated.values():
            if _is_text(item_id):
                ids.setdefault(item_id, line)
        _check_against_items(ids, items, VALIDATED, "validated_item_unknown", found)
    return found.finish()


# --- output -----------------------------------------------------------------


def _checked_groups(paths: dict[str, Path]) -> list[str]:
    groups = [name for name in FILE_NAMES if name in paths]
    pairs = ((RECORDS, VALIDATED), (VARIANTS, VALIDATED), (ITEMS, RECORDS), (ITEMS, VALIDATED))
    if any(a in paths and b in paths for a, b in pairs):
        groups.append(CROSS)
    return groups


def format_problems(problems: list[Problem], paths: dict[str, Path] | None = None) -> str:
    """The text to print. With the paths given to check_run(), files without
    problems are listed too, and the verdict is left out unless both records.jsonl
    and validated.jsonl were checked."""
    checked = _checked_groups(paths) if paths is not None else []
    parts = []
    for file, owner in OWNERS.items():
        own = [p for p in problems if p.file == file]
        if own or file in checked:
            lines = [f"{p.severity} {p.file}: {p.message}" for p in own] or ["No problems found"]
            parts.append("\n".join([f"== {file} ({owner}) ==", *lines]))

    n_errors = sum(p.severity == ERROR for p in problems)
    counts = f"{n_errors} errors, {len(problems) - n_errors} warnings"
    if paths is not None and not (RECORDS in paths and VALIDATED in paths):
        absent = [name for name in FILE_NAMES if name not in paths]
        return "\n\n".join([*parts, f"{counts} in the files checked. Not checked: {_join(absent)}."])

    blocked = any(
        (p.severity == ERROR and p.file in BLOCKING_FILES) or (p.file, p.code) in BLOCKING_CODES
        for p in problems
    )
    verdict = "NO" if blocked else "YES, with caveats" if problems else "YES"
    return "\n\n".join([*parts, f"{counts}. Module 4 can build the report: {verdict}."])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the files the modules exchange.")
    parser.add_argument("--run-dir", type=Path, help="folder holding the files under their standard names")
    for name in (RECORDS, VALIDATED, ITEMS, VARIANTS):
        parser.add_argument(f"--{name.removesuffix('.jsonl')}", type=Path, help=f"path of {name}")
    parser.add_argument("--manifest", type=Path, help=f"path of {MANIFEST}")
    parser.add_argument("--strict", action="store_true", help="exit with code 1 on warnings too")
    args = parser.parse_args(argv)

    given = {
        RECORDS: args.records,
        VALIDATED: args.validated,
        ITEMS: args.items,
        VARIANTS: args.variants,
        MANIFEST: args.manifest,
    }
    given = {name: path for name, path in given.items() if path is not None}
    if args.run_dir is None and not given:
        parser.error("give --run-dir, or at least one file such as --records PATH")
    missing = [f"file not found: {path}" for path in given.values() if not path.is_file()]
    if args.run_dir is not None and not args.run_dir.is_dir():
        missing.append(f"folder not found: {args.run_dir}")
    if missing:
        print("\n".join(missing), file=sys.stderr)
        return 2

    paths = {}
    if args.run_dir is not None:
        paths = {name: args.run_dir / name for name in FILE_NAMES if (args.run_dir / name).is_file()}
    paths.update(given)
    if not paths:
        print(f"no files to check in {args.run_dir}. Expected: {_join(FILE_NAMES)}", file=sys.stderr)
        return 2

    problems = check_run(paths)
    print(format_problems(problems, paths))
    return int(any(p.severity == ERROR or args.strict for p in problems))


if __name__ == "__main__":
    sys.exit(main())

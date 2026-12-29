"""Run the whole Twist Test pipeline into one run folder.

    python -m twisttest.run_all --items data/items.jsonl
        --twists typos:0.05,0.10,0.20 digits_as_words arabic_digits rename_person spacing casing
        --seed 42 --model NAME --address http://127.0.0.1:8080/v1
        [--originals-runs 3] [--twisted-runs 1] [--temperature 0] [--claimed-accuracy 0.8]
        [--answer-mode numeric|exact]
        [--validator-address URL --validator-model NAME] [--skip-model-checks-for-safe]
        [--run-id ID] [--out-root runs/]

Stages, each through its own command line, in this order, into <out-root>/<run_id>/:
copy items; generate variants (Module 2); validate (Module 3); run the originals and
the twisted questions (Module 1); write run_manifest.json; build the report (Module 4);
then tools/check_files.py on the folder. It stops at the first stage that fails and
says which stage failed and why.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ROOT / "twisttest" / "prompts" / "gsm8k_v2.txt"  # default; v1 via --prompt
# The prompt for each --answer-mode when --prompt is not given.
PROMPTS = {"numeric": PROMPT, "exact": ROOT / "twisttest" / "prompts" / "short_answer_v1.txt"}
CHECKER = ROOT / "tools" / "check_files.py"
# The run id rule of Module 4 (twisttest/report/api.py): these characters, not starting with ".".
RUN_ID = re.compile(r"[A-Za-z0-9._-]+")
# The files of the shared contract that the manifest hashes, when present.
CONTRACT_FILES = ("items.jsonl", "variants.jsonl", "validated.jsonl", "records.jsonl",
                  "validator_summary.json", "handcheck.jsonl")
TAIL_LINES = 15


SECRET_FLAGS = ("--key",)
MASK = "***"
_secrets: list[str] = []  # values that must never be printed (the --key value)


def mask_command(command: list[str]) -> list[str]:
    """The command with the value after --key (or in --key=VALUE) replaced by ***."""
    masked = list(command)
    for index, part in enumerate(masked):
        if part in SECRET_FLAGS and index + 1 < len(masked):
            masked[index + 1] = MASK
        for flag in SECRET_FLAGS:
            if part.startswith(flag + "="):
                masked[index] = f"{flag}={MASK}"
    return masked


def redact(text: str) -> str:
    """The text with every secret value replaced by ***."""
    for secret in _secrets:
        if secret:
            text = text.replace(secret, MASK)
    return text


class StageFailed(Exception):
    def __init__(self, stage: str, why: str) -> None:
        super().__init__(f"{stage}: {why}")
        self.stage, self.why = stage, why


def valid_run_id(run_id: str) -> bool:
    return bool(RUN_ID.fullmatch(run_id)) and not run_id.startswith(".")


def make_run_id(model: str, seed: int, now: datetime | None = None) -> str:
    """<UTC time>-<model>-s<seed>, using only the characters Module 4 accepts."""
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-.") or "model"
    return f"{stamp}-{safe_model}-s{seed}"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_stage(stage: str, command: list[str]) -> str:
    """Run one stage, streaming its output. Raises StageFailed on a non-zero exit."""
    print(f"\n=== {stage}", flush=True)
    print(redact("$ " + " ".join(mask_command(command))), flush=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    tail: deque[str] = deque(maxlen=TAIL_LINES)
    lines: list[str] = []
    try:
        process = subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
    except OSError as error:
        raise StageFailed(stage, redact(f"could not start: {error}")) from error
    assert process.stdout is not None
    for line in process.stdout:
        print(redact(line), end="", flush=True)
        tail.append(redact(line.rstrip("\n")))
        lines.append(line)
    code = process.wait()
    if code != 0:
        why = f"exit code {code}. Last output:\n" + "\n".join(tail)
        raise StageFailed(stage, why)
    return "".join(lines)


def benchmark_of(items: Path) -> str | None:
    names = set()
    with items.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                names.add(json.loads(line).get("benchmark"))
    names.discard(None)
    return names.pop() if len(names) == 1 else (",".join(sorted(names)) or None)


def prompt_name(path: Path) -> str:
    """The prompt file as a repo-relative path when it is inside the repo, else absolute."""
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def write_manifest(run_dir: Path, args: argparse.Namespace, run_id: str) -> Path:
    files = {name: sha256(run_dir / name) for name in CONTRACT_FILES if (run_dir / name).is_file()}
    manifest = {
        "run_id": run_id,
        "model": args.model,
        "benchmark": benchmark_of(run_dir / "items.jsonl"),
        "claimed_accuracy": args.claimed_accuracy,
        "prompt": prompt_name(args.prompt),
        "prompt_sha256": sha256(args.prompt),
        "temperature": args.temperature,
        "answer_mode": args.answer_mode,
        "originals_runs": args.originals_runs,
        "twisted_runs": args.twisted_runs,
        "seed": args.seed,
        "twists": args.twists,
        "validator_model": args.validator_model,
        "model_checks_skipped_for_safe": args.skip_model_checks_for_safe,
        "files": files,
        # The key is never written to the manifest.
        "rerun_command": "python -m twisttest.run_all " + " ".join(mask_command(args.argv_for_manifest)),
    }
    path = run_dir / "run_manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the whole Twist Test pipeline.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--items", type=Path, required=True, help="items.jsonl in the contract format")
    parser.add_argument("--twists", nargs="+", action="extend", required=True, metavar="NAME[:S1,S2]",
                        help="twists as generate's --twist accepts them, e.g. typos:0.05,0.10 spacing")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", required=True, help="model under test")
    parser.add_argument("--address", required=True, help="OpenAI-compatible base URL of the model under test")
    parser.add_argument("--key", default=None, help="API key for the model (default: OPENAI_API_KEY or 'local')")
    parser.add_argument("--originals-runs", type=int, default=3)
    parser.add_argument("--twisted-runs", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--answer-mode",
        choices=("numeric", "exact"),
        default="numeric",
        help="numeric extraction for GSM8K, or normalized exact text matching",
    )
    parser.add_argument("--claimed-accuracy", type=float, default=None, help="fraction from 0 to 1")
    parser.add_argument("--validator-address", help="validator model URL (solver check); omit for rule checks only")
    parser.add_argument("--validator-model", help="validator model name; must differ from --model")
    parser.add_argument("--skip-model-checks-for-safe", action="store_true",
                        help='passed to validate: family "safe" variants get the rule checks only')
    parser.add_argument("--prompt", type=Path,
                        help="prompt template for the model under test "
                             "(default: twisttest/prompts/gsm8k_v2.txt, or short_answer_v1.txt with "
                             "--answer-mode exact; v1 is gsm8k_v1.txt)")
    parser.add_argument("--run-id", help="folder name under --out-root (default: generated)")
    parser.add_argument("--out-root", type=Path, default=Path("runs"))
    args = parser.parse_args(argv)
    args.prompt = (args.prompt or PROMPTS[args.answer_mode]).resolve()
    if not args.prompt.is_file():
        parser.error(f"--prompt: no such file: {args.prompt}")

    if args.originals_runs < 1 or args.twisted_runs < 1:
        parser.error("--originals-runs and --twisted-runs must be at least 1")
    if args.twisted_runs > args.originals_runs:
        parser.error("--twisted-runs cannot exceed --originals-runs: each twisted run is paired "
                     "with the original run of the same number")
    if args.claimed_accuracy is not None and not 0 <= args.claimed_accuracy <= 1:
        parser.error("--claimed-accuracy must be a fraction from 0 to 1, such as 0.8")
    if bool(args.validator_address) != bool(args.validator_model):
        parser.error("give both --validator-address and --validator-model, or neither (rule checks only)")
    if args.run_id is not None and not valid_run_id(args.run_id):
        parser.error("--run-id may use only letters, digits, '.', '_' and '-', and not start with '.'")
    if not args.items.is_file():
        parser.error(f"items file not found: {args.items}")
    args.argv_for_manifest = list(sys.argv[1:] if argv is None else argv)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _secrets[:] = [args.key] if args.key else []
    run_id = args.run_id or make_run_id(args.model, args.seed)
    out_root = args.out_root if args.out_root.is_absolute() else Path.cwd() / args.out_root
    run_dir = out_root / run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        print(f"Stopped before starting: {run_dir} already exists and is not empty. "
              "Use another --run-id.", file=sys.stderr)
        return 2
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run {run_id} -> {run_dir}")

    python = sys.executable
    items = run_dir / "items.jsonl"
    variants = run_dir / "variants.jsonl"
    validated = run_dir / "validated.jsonl"
    records = run_dir / "records.jsonl"
    model_cache = out_root / "cache" / "model"
    validator_cache = out_root / "cache" / "validator"

    try:
        print("\n=== copy items", flush=True)
        try:
            shutil.copyfile(args.items, items)
        except OSError as error:
            raise StageFailed("copy items", str(error)) from error
        print(f"copied {args.items} -> {items}")

        generate = [python, "-m", "twisttest.twists.generate", "--items", str(items),
                    "--seed", str(args.seed), "--out", str(variants)]
        for spec in args.twists:
            generate += ["--twist", spec]
        run_stage("generate variants (Module 2)", generate)

        validate = [python, "-m", "twisttest.checks.validate", "--items", str(items),
                    "--variants", str(variants), "--out", str(validated),
                    "--summary", str(run_dir / "validator_summary.json"),
                    "--model-under-test", args.model, "--cache-dir", str(validator_cache)]
        if args.validator_model:
            validate += ["--validator-address", args.validator_address,
                         "--validator-model", args.validator_model]
        if args.skip_model_checks_for_safe:
            validate.append("--skip-model-checks-for-safe")
        run_stage("validate (Module 3)", validate)

        runner = [python, "-m", "twisttest.runner.run", "--items", str(items),
                  "--address", args.address, "--model", args.model,
                  "--temperature", str(args.temperature), "--out", str(records),
                  "--cache-dir", str(model_cache), "--prompt", str(args.prompt),
                  "--answer-mode", args.answer_mode]
        if args.key is not None:
            runner += ["--key", args.key]
        run_stage("run originals (Module 1)", runner + ["--runs", str(args.originals_runs)])
        # Originals 1..twisted_runs are already in records.jsonl, so the runner skips them.
        run_stage("run twisted (Module 1)",
                  runner + ["--variants", str(validated), "--runs", str(args.twisted_runs)])

        print("\n=== write run_manifest.json", flush=True)
        try:
            manifest = write_manifest(run_dir, args, run_id)
        except (OSError, ValueError) as error:
            raise StageFailed("write run_manifest.json", str(error)) from error
        print(f"wrote {manifest}")

        run_stage("build report (Module 4)",
                  [python, "-m", "twisttest.report.build", "--run-dir", str(run_dir), "--strict"])
        run_stage("check files", [python, str(CHECKER), "--run-dir", str(run_dir)])
    except StageFailed as failure:
        print(redact(f"\nFAILED at stage '{failure.stage}': {failure.why}"), file=sys.stderr)
        return 1

    print(f"\nDone. Report: {run_dir / 'report.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

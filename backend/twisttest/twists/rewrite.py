"""Ask Gemini to rephrase questions and save every reply. The only networked step."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Callable

from dotenv import dotenv_values
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from .base import Item
from .generate import read_items
from .llm import (DEFAULT_REPLIES, STYLES, build_prompt, check_rewrite, clean_reply,
                  labels_for, load_replies, parse_batch, rewrite_key)

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT.parent / ".env"
GEMINI_ADDRESS = "https://generativelanguage.googleapis.com/v1beta/openai/"
KEY_NAMES = ("GEMINI_API_KEY", *(f"GEMINI_API_KEY_{i}" for i in range(1, 5)))
BAD_KEY_STATUSES = (400, 401, 403, 404)
ATTEMPTS = 6
QUESTIONS_PER_CALL = 5
# A batch reply is long, so allow far more time than for a single question.
TIMEOUT_SECONDS = 300


def load_settings(env_file: Path = ENV_FILE) -> tuple[list[str], str]:
    values = {**dotenv_values(env_file, encoding="utf-8-sig"), **os.environ}
    keys = [values.get(name, "") or "" for name in KEY_NAMES]
    unique = list(dict.fromkeys(k.strip() for k in keys if k.strip()))
    return unique, (values.get("GEMINI_MODEL") or "").strip()


def send(model: str, prompt: str, key: str, temperature: float) -> str:
    """One request, one API call: retries are left to `Caller`, so none are hidden."""
    client = OpenAI(base_url=GEMINI_ADDRESS, api_key=key, timeout=TIMEOUT_SECONDS, max_retries=0)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        response_format={"type": "json_object"},
    )
    choice = response.choices[0]
    if choice.finish_reason == "length":
        raise ValueError("reply was cut off; use a smaller --questions-per-call")
    if not choice.message.content:
        raise ValueError("model returned no text")
    return choice.message.content


class Caller:
    """Rotate over the keys, back off when throttled, and drop keys that fail."""

    def __init__(self, keys: list[str], model: str, temperature: float,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.keys = list(keys)
        self.all_keys = list(keys)
        self.model, self.temperature, self.sleep = model, temperature, sleep
        self.turn = 0
        self.requests = 0  # every request sent, retries included

    def redact(self, text: str) -> str:
        for key in self.all_keys:
            text = text.replace(key, "[key]")
        return " ".join(text.split())[:300]

    def __call__(self, prompt: str) -> str:
        failure = "no usable API key"
        for attempt in range(ATTEMPTS):
            if not self.keys:
                break
            key = self.keys[self.turn % len(self.keys)]
            self.turn += 1
            self.requests += 1
            try:
                return send(self.model, prompt, key, self.temperature)
            except APIStatusError as error:
                failure = self.redact(f"HTTP {error.status_code}: {error.message}")
                if error.status_code in BAD_KEY_STATUSES:
                    number = self.all_keys.index(key) + 1
                    print(f"  key number {number} dropped: {failure}", flush=True)
                    self.keys.remove(key)
                    continue
            except APITimeoutError as error:
                # Asking again would likely time out again and cost another call.
                raise RuntimeError("timed out; use a smaller --questions-per-call") from error
            except APIConnectionError as error:
                failure = self.redact(f"connection problem: {error}")
            self.sleep(min(2.0 ** (attempt + 1), 60.0))
        raise RuntimeError(failure)


def fetch(items: list[Item], styles: list[str], caller: Callable[[str], str], model: str,
          temperature: float, replies_path: Path, *, questions_per_call: int = QUESTIONS_PER_CALL,
          styles_per_call: int | None = None, delay: float = 0.0,
          sleep: Callable[[float], None] = time.sleep) -> dict[str, int]:
    """Ask for the missing rewrites, several questions per call, saving as they arrive."""
    replies_path = Path(replies_path)
    saved = load_replies(replies_path)
    other = {(r["model"], r["temperature"]) for r in saved.values()} - {(model, temperature)}
    if other:
        raise ValueError(f"{replies_path} holds replies from {other}; use another --replies file")
    counts = {"calls": 0, "saved": 0, "reused": 0, "failed": 0}
    # Questions missing the same styles can share a call without asking for extras.
    waiting: dict[tuple[str, ...], list[Item]] = {}
    for item in items:
        missing = tuple(s for s in styles if rewrite_key(s, item.question) not in saved)
        counts["reused"] += len(styles) - len(missing)
        if missing:
            waiting.setdefault(missing, []).append(item)
    batches = []
    for missing, group in waiting.items():
        size = styles_per_call or len(missing)
        for first_style in range(0, len(missing), size):
            for first in range(0, len(group), questions_per_call):
                batches.append((list(missing[first_style:first_style + size]),
                                group[first:first + questions_per_call]))
    replies_path.parent.mkdir(parents=True, exist_ok=True)
    for number, (wanted, group) in enumerate(batches, 1):
        labels = labels_for(len(group))
        print(f"batch {number}/{len(batches)}: {len(group)} questions x {len(wanted)} styles",
              flush=True)
        try:
            counts["calls"] += 1
            prompt = build_prompt(wanted, [item.question for item in group])
            rewrites = parse_batch(caller(prompt), labels, wanted)
        except (RuntimeError, ValueError) as error:
            counts["failed"] += len(group) * len(wanted)
            print(f"  FAILED: {error}", flush=True)
            continue
        with replies_path.open("a", encoding="utf-8", newline="\n") as stream:
            for label, item in zip(labels, group):
                results = []
                for style in wanted:
                    if style not in rewrites[label]:
                        counts["failed"] += 1
                        results.append(f"{style} MISSING")
                        continue
                    key = rewrite_key(style, item.question)
                    row = {"key": key, "item_id": item.item_id, "style": style, "model": model,
                           "temperature": temperature, "reply": rewrites[label][style]}
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    saved[key] = row
                    counts["saved"] += 1
                    problem = check_rewrite(item.question, clean_reply(row["reply"]))
                    if problem:
                        results.append(f"{style} {problem}")
                print(f"  {item.item_id}: {', '.join(results) or 'all ok'}", flush=True)
        sleep(delay)
    return counts


def write_review(path: Path, items: list[Item], styles: list[str], replies_path: Path) -> None:
    """A page for a person to read each rewrite next to its original."""
    saved = load_replies(replies_path)
    lines = ["# Rewrite review", "",
             "`passed code checks` means the numbers survived, not that the meaning did.", ""]
    for item in items:
        lines += [f"## {item.item_id} (answer {item.answer})", "",
                  f"**Original:** {item.question}", ""]
        for style in styles:
            row = saved.get(rewrite_key(style, item.question))
            if row is None:
                lines += [f"- **{style}**: no reply"]
                continue
            text = clean_reply(row["reply"])
            problem = check_rewrite(item.question, text)
            status = f"REJECTED, {problem}" if problem else "passed code checks"
            lines += [f"- **{style}** ({status}): {text}"]
        lines.append("")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, default=ROOT / "data" / "items.contract.jsonl")
    parser.add_argument("--limit", type=int, default=5, help="first N items (default 5)")
    parser.add_argument("--style", action="append", choices=list(STYLES),
                        help="repeatable; default is every style")
    parser.add_argument("--questions-per-call", type=int, default=QUESTIONS_PER_CALL,
                        help="questions sharing one API call (default 5; 10 also works)")
    parser.add_argument("--styles-per-call", type=int,
                        help="default: every style in the same call")
    parser.add_argument("--model", help="default: GEMINI_MODEL from .env")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between calls")
    parser.add_argument("--replies", type=Path, default=DEFAULT_REPLIES)
    parser.add_argument("--review", type=Path, default=ROOT / "data" / "llm_review.md")
    args = parser.parse_args(argv)
    keys, env_model = load_settings()
    model = args.model or env_model
    if not keys or not model:
        parser.error(f"set GEMINI_API_KEY (or _1 to _4) and GEMINI_MODEL in {ENV_FILE}")
    if args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.questions_per_call < 1 or (args.styles_per_call or 1) < 1:
        parser.error("--questions-per-call and --styles-per-call must be at least 1")
    styles = list(dict.fromkeys(args.style or STYLES))
    try:
        items = read_items(args.items)[: args.limit]
        caller = Caller(keys, model, args.temperature)
        counts = fetch(items, styles, caller, model, args.temperature, args.replies,
                       questions_per_call=args.questions_per_call,
                       styles_per_call=args.styles_per_call, delay=args.delay)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    write_review(args.review, items, styles, args.replies)
    print(f"{model}: {counts['calls']} batches, {caller.requests} API requests including "
          f"retries; rewrites saved {counts['saved']}, reused {counts['reused']}, "
          f"failed {counts['failed']}")
    print(f"Read the rewrites in {args.review}")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

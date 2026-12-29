"""Reading text in pictures, and comparing it with the text that should be there."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np

from twisttest.image.locks import NamedLocks

MIN_WORD = 2  # single characters are misread too often to judge a model on
_cache_dir: Path | None = None
_locks = NamedLocks()
_threads = threading.local()


def use_cache(folder: Path | None) -> None:
    """Keep readings on disk, so a repeated run does not read the same picture again."""
    global _cache_dir
    _cache_dir = folder


def _engine():
    """This thread's own reader. Two CPU threads each: more makes a single reading slower."""
    if hasattr(_threads, "engine"):
        return _threads.engine
    import logging

    from rapidocr import RapidOCR

    engine = RapidOCR(params={"EngineConfig.onnxruntime.intra_op_num_threads": 2,
                              "EngineConfig.onnxruntime.inter_op_num_threads": 1})
    logging.getLogger("RapidOCR").setLevel(logging.ERROR)  # "no text found" is a normal answer here
    _threads.engine = engine
    return engine


def read_lines(image: np.ndarray) -> list[str]:
    """The lines of text in an RGB picture."""
    digest = hashlib.sha256(repr(image.shape).encode() + image.tobytes()).hexdigest()
    path = _cache_dir / f"{digest}.json" if _cache_dir else None
    with _locks[digest]:
        if path and path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        found = _engine()(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        lines = [str(text) for text in (found.txts or ())]
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(f".{os.getpid()}.tmp")
            temporary.write_text(json.dumps(lines, ensure_ascii=False), encoding="utf-8")
            try:
                temporary.replace(path)
            except PermissionError:  # Windows: another run is reading the same entry
                temporary.unlink()
        return lines


def words(text: str) -> list[str]:
    """Lower-case words without punctuation."""
    return [word for word in re.findall(r"[^\W_]+", text.casefold()) if len(word) >= MIN_WORD]


def _pieces(text: str, vocabulary: set[str]) -> list[str] | None:
    """The words that make up a run of letters exactly, or None.

    "fresh500ml" is fresh + 500ml, but "shampooo" is not shampoo: a letter is left over.
    """
    best: dict[int, list[str]] = {0: []}
    for end in range(1, len(text) + 1):
        for word in vocabulary:
            start = end - len(word)
            if start in best and text.startswith(word, start):
                best[end] = best[start] + [word]
                break
    return best.get(len(text))


def found_words(lines: list[str], expected: list[str]) -> set[str]:
    """Which expected words were read exactly, allowing for wrong spaces between words."""
    vocabulary = set(expected)
    found: set[str] = set()
    for line in lines:
        tokens = re.findall(r"[^\W_]+", line.casefold())
        for text in ("".join(tokens), *tokens):
            found.update(_pieces(text, vocabulary) or ())
    return found


def nearest(word: str, lines: list[str]) -> str | None:
    """What was read in place of a missing word, or None if nothing is close."""
    candidates = [token for line in lines for token in words(line)]
    scored = [(SequenceMatcher(None, word, token).ratio(), token) for token in candidates]
    score, token = max(scored, default=(0.0, None))
    return token if score >= 0.6 else None


def read_views(image: np.ndarray, wanted: list[str]) -> list[str]:
    """Lines read at normal size and, if a wanted word is missing, also at double size,
    because small print is missed at one of them."""
    lines = read_lines(image)
    if max(image.shape[:2]) <= 1100 and found_words(lines, wanted) != set(wanted):
        lines = lines + read_lines(cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
    return lines

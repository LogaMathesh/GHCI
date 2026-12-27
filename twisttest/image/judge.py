"""An AI judge that looks at the clean photo and the output and answers yes/no questions.

It is told only the clean request, never which harder version was used or what the
code measured, so its answers are independent of both.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from openai import InternalServerError

from twisttest.image.items import ImageItem
from twisttest.image.locks import NamedLocks
from twisttest.runner.adapter import ask
from twisttest.runner.cache import ReplyCache

BUSY_WAITS = (5, 10, 20, 40, 60)  # seconds between tries while the judge is overloaded
ATTEMPTS = 2  # an unreadable reply is asked for once more
PROMPT = """You check edited product photos. Image 1 is the original photo. Image 2 is an AI's edit of it.

The product: {product}
The edit that was requested: {request}

Look closely at image 2 and answer every question below with "yes", "no" or "unsure".
Judge only what you can see. Do not assume the edit worked. Zoom in on small text letter by letter.

{questions}

Reply with JSON only, one entry per question id:
{{"answers": {{"<id>": {{"answer": "yes|no|unsure", "why": "at most 12 words"}}}}}}"""

# Quality questions: yes means there is a defect.
DEFECTS = {
    "defect_floating": "Does the product float, or lack a believable contact point or shadow?",
    "defect_melted": "Are any objects melted, warped, or merged into each other?",
    "defect_seams": "Are there visible cut-out edges, halos, or seams around the product?",
    "defect_garbled": "Are there garbled letters or meaningless textures outside the product's own label?",
    "defect_extra": "Is there an extra or duplicated copy of the product, or a stray object nobody asked for?",
}


def questions_for(item: ImageItem) -> dict[str, str]:
    """Question id -> question. Ids starting with "defect_" are bad when answered yes."""
    questions = {f"instruction_{n}": text for n, text in enumerate(item.asks, start=1)}
    for name, want in item.counts.items():
        side = f", all to the {want['side']} of the product" if want["side"] else ""
        questions[f"count_{name}"] = f"Are there exactly {want['count']} {name}(s) in the picture{side}?"
    if item.add_text:
        questions["add_text"] = f'Does the added text read exactly "{item.add_text}"?'
    questions["product_same"] = ("Is the product in image 2 the same product as in image 1, with the "
                                 "same shape, proportions and colours?")
    if item.label_text:
        questions["label_same"] = ("Is all text and artwork printed on the product the same as in "
                                   "image 1, with no changed, missing or distorted letters?")
    return {**questions, **DEFECTS}


def _data_url(image: np.ndarray) -> str:
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(data.tobytes()).decode()


def read_reply(reply: str, questions: dict[str, str]) -> dict[str, dict] | None:
    """The answers, or None if the reply is not the JSON asked for. A question the
    judge skipped, or answered with anything but yes or no, counts as unsure."""
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        answers = json.loads(match.group())["answers"] if match else None
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    if not isinstance(answers, dict):
        return None
    clean = {}
    for name in questions:
        entry = answers.get(name)
        entry = entry if isinstance(entry, dict) else {"answer": entry}
        answer = str(entry.get("answer")).strip().lower()
        clean[name] = {"answer": answer if answer in ("yes", "no") else "unsure",
                       "why": str(entry.get("why") or "")[:200]}
    return clean


class Judge:
    def __init__(self, address: str, model: str, key: str, cache: Path,
                 ask_fn: Callable[..., str] = ask) -> None:
        self.address, self.model, self._key = address.rstrip("/"), model, key
        self._cache, self._ask = ReplyCache(cache), ask_fn
        self._locks = NamedLocks()

    def _reply(self, key: str, content: list[dict], attempt: int) -> str:
        def call() -> str:
            for wait in BUSY_WAITS:
                try:
                    return self._ask(self.address, self.model, content, self._key, 0.0)
                except InternalServerError:  # any 5xx
                    print(f"judge is busy, waiting {wait}s", flush=True)
                    time.sleep(wait)
            return self._ask(self.address, self.model, content, self._key, 0.0)

        try:
            return self._cache.get_or_call(self.model, key, 0.0, attempt, call)
        except PermissionError:  # Windows: another run just saved the same answer
            time.sleep(0.5)
            return self._cache.get_or_call(self.model, key, 0.0, attempt, call)

    def look(self, item: ImageItem, clean: np.ndarray, output: np.ndarray) -> dict[str, dict]:
        questions = questions_for(item)
        text = PROMPT.format(product=item.product, request=item.request,
                             questions="\n".join(f"- {k}: {q}" for k, q in questions.items()))
        content = [{"type": "text", "text": text},
                   {"type": "image_url", "image_url": {"url": _data_url(clean)}},
                   {"type": "image_url", "image_url": {"url": _data_url(output)}}]
        pictures = [hashlib.sha256(image.tobytes()).hexdigest() for image in (clean, output)]
        # The cache is keyed by text, so the pictures go in as fingerprints.
        key = json.dumps([self.address, text, *pictures], ensure_ascii=False)
        for attempt in range(1, ATTEMPTS + 1):
            with self._locks[key]:  # two identical outputs are judged once
                reply = self._reply(key, content, attempt)
            answers = read_reply(reply, questions)
            if answers is not None:
                return answers
        return {name: {"answer": "unsure", "why": "the judge's reply could not be read"}
                for name in questions}

"""Ask an image-editing model for one edited picture.

"openai": POST {address}/images/edits, multipart. Also spoken by many other servers.
"gemini": POST {address}/interactions, Google's image API.
"cloudflare": POST {address}/{model}, multipart. Has a free daily allowance.

The key travels only in a header. Nothing here writes it anywhere.
"""

from __future__ import annotations

import base64
import binascii
import io
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx
from PIL import Image

from twisttest.runner.adapter import RATE_LIMIT_RETRIES, rate_limit_wait

PROVIDERS = {
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "cloudflare": "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run",
}
# The longest photo side each provider accepts, where that is less than the usual size.
MAX_SIDES = {"cloudflare": 504}  # "smaller than 512x512"
TIMEOUT_SECONDS = 300.0
RETRIES = 3
BACKOFF_SECONDS = 1.0
REFUSAL_WORDS = ("moderation", "safety", "content_policy", "content policy", "blocked", "prohibited", "flagged")
# A 429 saying this will not go away by waiting a minute.
QUOTA_WORDS = ("per day", "daily", "limit: 0")
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


class SetupError(RuntimeError):
    """The key, address or model name is wrong, so every call would fail."""


class CallFailed(RuntimeError):
    """This call failed for a reason that says nothing about the model's ability."""


@dataclass(frozen=True)
class Edit:
    image: bytes | None  # None: the model answered without a picture
    seconds: float  # the successful call only, without retries and waiting
    retries: int = 0
    note: str = ""  # what the model said instead of returning a picture
    usage: dict = field(default_factory=dict)


def _message(response: httpx.Response) -> str:
    try:
        body = response.json()
        body = body[0] if isinstance(body, list) and body else body  # Google wraps errors in a list
        error = body.get("error") or (body.get("errors") or [None])[0]  # Cloudflare lists them
        text = error.get("message") if isinstance(error, dict) else error
        code = error.get("code") if isinstance(error, dict) else None
        return " ".join(str(part) for part in (code, text) if part) or response.text[:300]
    except (ValueError, AttributeError):
        return response.text[:300]


def _post(client: httpx.Client, url: str, **request) -> tuple[httpx.Response, float, int]:
    """The response, its seconds and the number of retries before it."""
    failures = limited = 0
    while True:
        started = time.perf_counter()
        try:
            response = client.post(url, **request)
        except httpx.TransportError as error:
            if failures == RETRIES:
                raise CallFailed(f"no answer from the server: {type(error).__name__}") from error
        else:
            seconds = time.perf_counter() - started
            if response.status_code == 429:
                message = _message(response)
                if any(word in message.lower() for word in QUOTA_WORDS):
                    raise SetupError(f"no allowance left for this model: {message} Finished pictures are "
                                     "kept: start the same command again when the allowance is renewed.")
                limited += 1
                if limited > RATE_LIMIT_RETRIES:
                    raise CallFailed("still rate limited after all retries")
                time.sleep(rate_limit_wait(Exception(message), limited))
                continue
            if response.status_code < 500:
                return response, seconds, failures + limited
            if failures == RETRIES:
                raise CallFailed(f"server error {response.status_code}: {_message(response)}")
        time.sleep(BACKOFF_SECONDS * 2**failures)
        failures += 1


def _check(response: httpx.Response) -> str | None:
    """None if the call worked, or the refusal text. Raises for anything else."""
    if response.is_success:
        return None
    message = _message(response)
    # Google reports a wrong key as a plain 400.
    if response.status_code in (401, 403, 404) or "api key not valid" in message.lower():
        raise SetupError(f"HTTP {response.status_code}: {message}")
    if response.status_code == 400 and any(word in message.lower() for word in REFUSAL_WORDS):
        return message
    raise CallFailed(f"HTTP {response.status_code}: {message}")


def _decode(data: object) -> bytes:
    try:
        return base64.b64decode(str(data), validate=True)
    except (binascii.Error, ValueError) as error:
        raise CallFailed("the picture in the reply is not valid base64") from error


def _download(client: httpx.Client, url: str, address: str) -> bytes:
    parts = urlsplit(url)
    local = parts.hostname in LOCAL_HOSTS and urlsplit(address).hostname in LOCAL_HOSTS
    if parts.scheme != "https" and not local:
        raise CallFailed("the reply links to a picture that is not on https")
    try:
        response = client.get(url)  # no key: the link may be on another host
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise CallFailed(f"could not download the picture: {type(error).__name__}") from error
    return response.content


def _openai(client, address, model, request, photo, key, params) -> Edit:
    response, seconds, retries = _post(
        client, f"{address}/images/edits", headers={"Authorization": f"Bearer {key}"},
        data={"model": model, "prompt": request, **params},
        files={"image": ("photo.png", photo, "image/png")},
    )
    refusal = _check(response)
    if refusal is not None:
        return Edit(None, seconds, retries, refusal)
    body = response.json()
    first = (body.get("data") or [{}])[0]
    if first.get("b64_json"):
        image = _decode(first["b64_json"])
    elif first.get("url"):
        image = _download(client, first["url"], address)
    else:
        image = None
    note = "" if image else "the reply held no picture"
    return Edit(image, seconds, retries, note, body.get("usage") or {})


def _gemini(client, address, model, request, photo, key, params) -> Edit:
    body: dict = {
        "model": model,
        "input": [
            {"type": "text", "text": request},
            {"type": "image", "mime_type": "image/png", "data": base64.b64encode(photo).decode()},
        ],
    }
    if params:  # e.g. image_size=1K, aspect_ratio=1:1
        body["response_format"] = {"type": "image", **params}
    response, seconds, retries = _post(
        client, f"{address}/interactions", json=body, headers={"x-goog-api-key": key},
    )
    refusal = _check(response)
    if refusal is not None:
        return Edit(None, seconds, retries, refusal)
    reply = response.json()
    image, said = None, []
    for step in reply.get("steps") or []:
        if step.get("type") != "model_output":
            continue
        for part in step.get("content") or []:
            if part.get("type") == "image" and part.get("data"):
                image = _decode(part["data"])  # the last one is the finished picture
            elif part.get("type") == "text":
                said.append(str(part.get("text") or ""))
    note = "" if image else (" ".join(said).strip()[:300] or "the reply held no picture")
    return Edit(image, seconds, retries, note, reply.get("usage") or {})


def _cloudflare(client, address, model, request, photo, key, params) -> Edit:
    with Image.open(io.BytesIO(photo)) as picture:
        scale = 1024 / max(picture.size)
        width, height = (max(16, round(side * scale / 16) * 16) for side in picture.size)
    response, seconds, retries = _post(
        client, f"{address}/{model}", headers={"Authorization": f"Bearer {key}"},
        data={"prompt": request, "width": str(width), "height": str(height), **params},
        files={"input_image_0": ("photo.png", photo, "image/png")},
    )
    refusal = _check(response)
    if refusal is not None:
        return Edit(None, seconds, retries, refusal)
    body = response.json()
    image = (body.get("result") or body).get("image")
    return Edit(_decode(image) if image else None, seconds, retries, "" if image else "the reply held no picture")


def edit(provider: str, address: str, model: str, request: str, photo: bytes, key: str,
         params: dict[str, str] | None = None) -> Edit:
    """One edited picture. Raises SetupError or CallFailed; a refusal is a normal Edit."""
    call = {"openai": _openai, "gemini": _gemini, "cloudflare": _cloudflare}[provider]
    with httpx.Client(timeout=TIMEOUT_SECONDS, follow_redirects=False) as client:
        try:
            return call(client, address.rstrip("/"), model, request, photo, key, params or {})
        except (KeyError, TypeError, AttributeError, ValueError) as error:
            raise CallFailed(f"unexpected reply format: {type(error).__name__}") from error

"""OpenAI-compatible chat-completion adapter."""
import os
import re
import sys
import time

from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError

RETRIES = 3
BACKOFF_SECONDS = 0.25

# Rate limits (HTTP 429) have their own, longer retry budget.
RATE_LIMIT_RETRIES = 8
RATE_LIMIT_FIRST_WAIT = 2.0
RATE_LIMIT_MAX_WAIT = 60.0
RATE_LIMIT_MARGIN = 0.5
_TRY_AGAIN = re.compile(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s)\b", re.IGNORECASE)


def rate_limit_wait(error: Exception, retry: int) -> float:
    """Seconds to wait before rate-limit retry number ``retry`` (1-based).

    Uses "try again in 1.76s" (or "...in 500ms") from the error message plus a small
    margin when it can be read; otherwise 2, 4, 8, ... seconds, at most 60.
    """
    match = _TRY_AGAIN.search(str(error))
    if match:
        seconds = float(match.group(1)) / (1000 if match.group(2).lower() == "ms" else 1)
        return min(seconds + RATE_LIMIT_MARGIN, RATE_LIMIT_MAX_WAIT)
    return min(RATE_LIMIT_FIRST_WAIT * 2 ** (retry - 1), RATE_LIMIT_MAX_WAIT)


def ask(
    address: str,
    model: str,
    prompt: str,
    key: str | None = None,
    temperature: float = 0.0,
) -> str:
    if key is None:
        key = os.environ.get("OPENAI_API_KEY", "local")
    client = OpenAI(base_url=address, api_key=key, timeout=60, max_retries=0)
    timeouts = 0
    rate_limits = 0
    while True:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
            )
            text = response.choices[0].message.content
            if not isinstance(text, str):
                raise ValueError("Model returned no text content")
            return text
        except (APITimeoutError, APIConnectionError):
            if timeouts == RETRIES:
                raise
            time.sleep(BACKOFF_SECONDS * (2**timeouts))
            timeouts += 1
        except RateLimitError as error:
            if rate_limits == RATE_LIMIT_RETRIES:
                raise
            rate_limits += 1
            wait = rate_limit_wait(error, rate_limits)
            print(
                f"rate limited, waiting {wait:g}s (retry {rate_limits}/{RATE_LIMIT_RETRIES})",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(wait)

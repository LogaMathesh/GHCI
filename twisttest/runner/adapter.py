"""OpenAI-compatible chat-completion adapter."""
import os
import time

from openai import APIConnectionError, APITimeoutError, OpenAI

RETRIES = 3
BACKOFF_SECONDS = 0.25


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
    for attempt in range(RETRIES + 1):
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
            if attempt == RETRIES:
                raise
            time.sleep(BACKOFF_SECONDS * (2**attempt))
    raise RuntimeError("Model request exhausted retries")

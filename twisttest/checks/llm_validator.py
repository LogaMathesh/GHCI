"""Optional LLM-assisted semantic validator for Module 3.

Uses an independent model (different from Module 1's evaluation model) to
verify semantic equivalence without rewriting or repairing the variant.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Callable

from dotenv import load_dotenv

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
DEFAULT_VALIDATOR_MODEL = "gemini-2.5-flash"


@dataclass(frozen=True)
class LLMCheckResult:
    """Structured judgment returned by the LLM validator."""

    available: bool
    equivalent: bool | None
    reason: str
    model: str | None = None
    cached: bool = False


class LLMValidator:
    """Independent LLM semantic equivalence checker with caching and safe error handling."""

    def __init__(
        self,
        *,
        model: str | None = None,
        eval_model: str | None = None,
        client_fn: Callable[[str, str], str] | None = None,
    ) -> None:
        load_dotenv()
        self.eval_model = (
            eval_model or os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
        )
        self.model = (
            model
            or os.getenv("VALIDATOR_GEMINI_MODEL", "").strip()
            or DEFAULT_VALIDATOR_MODEL
        )
        if self.model == self.eval_model:
            raise ValueError(
                f"Validator model '{self.model}' must be different from the "
                f"Module 1 evaluation model '{self.eval_model}'."
            )
        self._client_fn = client_fn
        self._cache: dict[tuple[str, str], LLMCheckResult] = {}

    def _build_prompt(self, original_question: str, variant_question: str) -> str:
        return (
            "You are a strict mathematical equivalence validator. "
            "Compare the Original Question and the Variant Question. "
            "Do NOT rewrite or fix the variant. "
            "Respond ONLY with valid JSON: "
            '{"equivalent": true/false, "reason": "brief explanation"}.\n\n'
            f"Original Question:\n{original_question}\n\n"
            f"Variant Question:\n{variant_question}"
        )

    def _call_gemini(self, prompt: str) -> str:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        from google import genai  # local import so offline tests need no SDK call

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=self.model,
            contents=prompt,
        )
        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError("Empty response from validator model.")
        return text

    def check(self, original_question: str, variant_question: str) -> LLMCheckResult:
        """Check semantic equivalence, returning a safe structured result."""
        cache_key = (original_question, variant_question)
        if cache_key in self._cache:
            cached_res = self._cache[cache_key]
            return LLMCheckResult(
                available=cached_res.available,
                equivalent=cached_res.equivalent,
                reason=cached_res.reason,
                model=cached_res.model,
                cached=True,
            )

        prompt = self._build_prompt(original_question, variant_question)
        try:
            raw_text = (
                self._client_fn(self.model, prompt)
                if self._client_fn is not None
                else self._call_gemini(prompt)
            )
        except Exception as exc:
            # Never expose API keys in error messages
            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            msg = str(exc)
            if api_key and api_key in msg:
                msg = msg.replace(api_key, "[REDACTED]")
            return LLMCheckResult(
                available=False,
                equivalent=None,
                reason=f"LLM validator unavailable: {msg}",
                model=self.model,
            )

        try:
            cleaned = raw_text.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.strip("`").removeprefix("json").strip()
            parsed: Any = json.loads(cleaned)
            if not isinstance(parsed, dict) or "equivalent" not in parsed:
                raise ValueError("Missing 'equivalent' boolean field in JSON.")
            equivalent = bool(parsed["equivalent"])
            reason = str(parsed.get("reason", "No reason provided."))
        except Exception as exc:
            return LLMCheckResult(
                available=False,
                equivalent=None,
                reason=f"Invalid LLM validator response: {exc}",
                model=self.model,
            )

        result = LLMCheckResult(
            available=True,
            equivalent=equivalent,
            reason=reason,
            model=self.model,
            cached=False,
        )
        self._cache[cache_key] = result
        return result

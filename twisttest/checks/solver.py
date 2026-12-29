"""Second-model solver check for Module 3.

The validator model solves the original and the variant with Module 1's prompt,
``ask``, ``extract`` and ``is_correct``:

- original correct, variant correct          -> passed
- original correct, variant wrong            -> flagged
- original wrong or unreadable               -> unverified (no information)
- original correct, variant unreadable       -> unverified (unreadable is never "wrong")
- the model could not be reached             -> unverified

The validator model must never be the model under test; ``Solver`` refuses to start.
Replies are cached on disk (Module 1's cache) so reruns do not call the model again.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from twisttest.runner.adapter import ask as module1_ask
from twisttest.runner.cache import ReplyCache
from twisttest.scoring.extract import extract, is_correct

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROMPT = ROOT / "twisttest" / "prompts" / "gsm8k_v1.txt"
CACHE_RUN = 1  # one fixed run number: the validator's reply to a prompt is reused

AskFn = Callable[..., str]


def same_model(a: str | None, b: str | None) -> bool:
    return bool(a and b and a.strip().casefold() == b.strip().casefold())


@dataclass(frozen=True)
class Solve:
    reply: str | None
    extracted: str | None
    correct: bool | None
    error: str | None = None


@dataclass(frozen=True)
class SolverResult:
    status: str  # "passed" | "flagged" | "unverified"
    reason: str
    model: str
    original_extracted: str | None
    original_correct: bool | None
    variant_extracted: str | None
    variant_correct: bool | None


class Solver:
    def __init__(
        self,
        address: str,
        model: str,
        *,
        model_under_test: str,
        key: str | None = None,
        temperature: float = 0.0,
        cache_dir: str | Path | None = None,
        prompt_path: str | Path = DEFAULT_PROMPT,
        ask_fn: AskFn | None = None,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("The validator model name is required.")
        if not model_under_test or not model_under_test.strip():
            raise ValueError(
                "The model under test is required, so the validator can refuse to be the same model."
            )
        if same_model(model, model_under_test):
            raise ValueError(
                f"Refusing to run: validator model '{model}' is the model under test "
                f"'{model_under_test}'. Use a different validator model."
            )
        self.address = address
        self.model = model
        self.model_under_test = model_under_test
        self.key = key
        self.temperature = temperature
        self.prompt_template = Path(prompt_path).read_text(encoding="utf-8")
        self._cache = ReplyCache(Path(cache_dir)) if cache_dir is not None else None
        self._memory: dict[str, str] = {}
        self._ask = ask_fn

    def _reply(self, prompt: str) -> str:
        if prompt in self._memory:
            return self._memory[prompt]
        ask_fn = self._ask or module1_ask

        def call() -> str:
            return ask_fn(self.address, self.model, prompt, self.key, self.temperature)

        if self._cache is not None:
            reply = self._cache.get_or_call(self.model, prompt, self.temperature, CACHE_RUN, call)
        else:
            reply = call()
        self._memory[prompt] = reply
        return reply

    def solve(self, question: str, answer: str) -> Solve:
        prompt = self.prompt_template.replace("{question}", question)
        try:
            reply = self._reply(prompt)
        except Exception as exc:  # network, timeout, bad response: no information
            return Solve(None, None, None, f"{type(exc).__name__}: {exc}")
        extracted = extract(reply)
        return Solve(reply, extracted, is_correct(extracted, answer))

    def check(
        self,
        original_question: str,
        original_answer: str,
        variant_question: str,
        variant_answer: str,
    ) -> tuple[SolverResult, Solve]:
        """Return the verdict and the solve of the original (for the validator's accuracy)."""
        original = self.solve(original_question, original_answer)
        variant = self.solve(variant_question, variant_answer) if original.correct is True else None

        def result(status: str, reason: str) -> SolverResult:
            return SolverResult(
                status=status,
                reason=reason,
                model=self.model,
                original_extracted=original.extracted,
                original_correct=original.correct,
                variant_extracted=variant.extracted if variant else None,
                variant_correct=variant.correct if variant else None,
            )

        if original.error is not None:
            return result("unverified", f"Solver could not reach the validator model: {original.error}"), original
        if original.correct is not True:
            what = "could not answer" if original.correct is None else "answered wrongly"
            return result(
                "unverified",
                f"Solver ({self.model}) {what} the original question "
                f"(read {original.extracted!r}, expected {original_answer!r}); no information.",
            ), original
        assert variant is not None
        if variant.error is not None:
            return result("unverified", f"Solver could not reach the validator model: {variant.error}"), original
        if variant.correct is None:
            return result(
                "unverified",
                f"Solver ({self.model}) solved the original but its answer to the variant could not be read.",
            ), original
        if variant.correct is False:
            return result(
                "flagged",
                f"Solver ({self.model}) solved the original correctly but the variant incorrectly "
                f"(read {variant.extracted!r}, expected {variant_answer!r}).",
            ), original
        return result("passed", f"Solver ({self.model}) solved both the original and the variant."), original

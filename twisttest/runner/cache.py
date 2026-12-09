"""Persistent cache for model replies."""
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Callable


def cache_key(model: str, prompt: str, temperature: float, run: int) -> str:
    payload = json.dumps(
        [model, prompt, float(temperature), run],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ReplyCache:
    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    def get_or_call(
        self,
        model: str,
        prompt: str,
        temperature: float,
        run: int,
        call: Callable[[], str],
    ) -> str:
        digest = cache_key(model, prompt, temperature, run)
        path = self.directory / f"{digest}.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("key") != digest or not isinstance(saved.get("reply"), str):
                raise ValueError(f"Invalid cached reply: {path}")
            return saved["reply"]

        reply = call()
        if not isinstance(reply, str):
            raise TypeError("Cached model reply must be text")

        self.directory.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.directory,
                prefix=f"{digest}.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary_path = Path(file.name)
                json.dump({"key": digest, "reply": reply}, file, ensure_ascii=False)
            temporary_path.replace(path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
        return reply

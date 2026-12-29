"""A tiny, deterministic OpenAI-compatible model server for pipeline checks.

    python tools/stub_model_server.py [--port 8089] [--host 127.0.0.1]

POST /v1/chat/completions answers with "... Answer: N", where N is the first
number in the text of the last user message (or "Answer: none" if it has no
number). Same request, same reply. Standard library only; for local testing,
never a real model. Point the runner at it with --address http://127.0.0.1:8089/v1.
"""

from __future__ import annotations

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_PORT = 8089
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")  # \d also matches Arabic-Indic digits


def _content_text(content: object) -> str:
    """Message content as text: a plain string or a list of {"type": "text", "text": ...} parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def user_text(body: dict) -> str:
    messages = body.get("messages") or []
    users = [m for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    return _content_text(users[-1].get("content")) if users else ""


def reply_for(text: str) -> str:
    match = NUMBER.search(text)
    answer = match.group(0) if match else "none"
    return f"Stub model: I read the first number in the question.\nAnswer: {answer}"


def completion(body: dict) -> dict:
    content = reply_for(user_text(body))
    return {
        "id": "chatcmpl-stub",
        "object": "chat.completion",
        "created": 0,
        "model": body.get("model", "stub"),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "TwistTestStub/1.0"

    def _send(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:  # noqa: N802 (http.server naming)
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            self._send(404, {"error": {"message": f"unknown path {self.path}"}})
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send(400, {"error": {"message": "body is not JSON"}})
            return
        if not isinstance(body, dict):
            self._send(400, {"error": {"message": "body must be a JSON object"}})
            return
        self._send(200, completion(body))

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self._send(200, {"object": "list", "data": [{"id": "stub", "object": "model"}]})
        else:
            self._send(404, {"error": {"message": f"unknown path {self.path}"}})

    def log_message(self, format: str, *args: object) -> None:  # quiet by default
        pass


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Deterministic OpenAI-compatible stub model server.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Stub model server on http://{args.host}:{args.port}/v1 (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

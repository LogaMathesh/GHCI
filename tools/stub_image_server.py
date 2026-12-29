"""A fake image model and a fake judge, to try the image tests without a key.

    python tools/stub_image_server.py [--port 8090]

Image models (POST /v1/images/edits, /v1beta/interactions and /ai/run/<model>):
  stub-echo    returns the photo unchanged
  stub-good    puts the product on a wooden table and adds quoted text
  stub-sloppy  the same, but damages the product in about half of the pictures
Judge (POST /v1/chat/completions, model stub-judge): says the request was followed when
the background changed, and sees no other problem. It is a script, not an AI.

Same request, same reply. It works on the drawn sample pack only (white backgrounds).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import re
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_PORT = 8090
MODELS = ("stub-echo", "stub-good", "stub-sloppy", "stub-judge")
DAMAGES = ("recolour", "stretch", "smear", "none", "none", "none")


def _load(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).copy()


def _wood(height: int, width: int) -> np.ndarray:
    rng = np.random.default_rng(7)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (height, width)).astype(np.float32), (0, 0), sigmaX=60, sigmaY=1.5)
    grain = grain / (np.abs(grain).max() + 1e-6)
    wood = np.full((height, width, 3), (176, 128, 84), np.float32) + grain[..., None] * 45
    wood[: height // 3] = (214, 208, 198)
    return np.clip(wood, 0, 255).astype(np.uint8)


def _background(photo: np.ndarray) -> np.ndarray:
    """True on near-white pixels connected to the picture's edge."""
    white = (photo.min(axis=2) > 200).astype(np.uint8)
    _, labels = cv2.connectedComponents(white)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    return np.isin(labels, edge[edge > 0]) & (white > 0)


def edit_picture(model: str, request: str, photo: np.ndarray) -> np.ndarray:
    if model == "stub-echo":
        return photo
    product = ~_background(photo)
    height, width = product.shape
    scene = photo.copy()
    ys, xs = np.nonzero(product)
    middle, centre = int((ys.min() + ys.max()) / 2), int((xs.min() + xs.max()) / 2)
    scale_x = 0.85
    if model == "stub-sloppy":
        # The request is part of the choice, so harder versions can turn out differently.
        digest = hashlib.sha256(request.encode() + photo.tobytes()).digest()
        damage = DAMAGES[digest[0] % len(DAMAGES)]
        if damage == "recolour":
            scene[product] = scene[product][:, [2, 0, 1]]
        elif damage == "stretch":
            scale_x = 1.15
        elif damage == "smear":
            box = np.s_[middle:middle + height // 6, centre - width // 6:centre + width // 6]
            scene[box] = cv2.GaussianBlur(scene[box], (0, 0), 9)
    move = np.float32([[scale_x, 0, centre * (1 - scale_x) + 20], [0, 0.85, ys.max() * 0.15 - 10]])
    scene = cv2.warpAffine(scene, move, (width, height), flags=cv2.INTER_AREA)
    alpha = cv2.warpAffine(product.astype(np.float32), move, (width, height))[..., None]
    result = Image.fromarray((scene * alpha + _wood(height, width) * (1 - alpha)).astype(np.uint8))
    text = re.search(r'"([^"]+)"', request)
    if text:
        ImageDraw.Draw(result).text((width / 2, 14), text.group(1), font=ImageFont.load_default(56),
                                    fill="#111111", anchor="mt")
    return np.asarray(result)


def _png(image: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def judge_reply(content: list[dict]) -> str:
    text = " ".join(p["text"] for p in content if p.get("type") == "text")
    first, second = (_load(base64.b64decode(p["image_url"]["url"].split(",", 1)[1]))
                     for p in content if p.get("type") == "image_url")
    corner = np.s_[-60:, :60]
    changed = float(np.abs(first[corner].astype(int) - second[corner].astype(int)).mean()) > 15
    answers = {}
    for name in re.findall(r"^- (\w+):", text, re.MULTILINE):
        if name.startswith("defect_"):
            answers[name] = {"answer": "no", "why": "nothing seen"}
        elif name.startswith("instruction_"):
            answers[name] = {"answer": "yes" if changed else "no",
                             "why": "wooden table" if changed else "the background is unchanged"}
        elif name == "add_text":
            answers[name] = {"answer": "yes" if changed else "no", "why": "scripted answer"}
        else:
            answers[name] = {"answer": "yes", "why": "looks the same"}
    return json.dumps({"answers": answers})


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        """The model lists that a connection check reads. No picture is made."""
        if self.path == "/v1/models":
            self._send(200, {"object": "list", "data": [{"id": name, "object": "model"} for name in MODELS]})
        elif self.path.startswith("/v1beta/models/") and self.path.rsplit("/", 1)[1] in MODELS:
            self._send(200, {"name": self.path.removeprefix("/v1beta/")})
        else:
            self._send(404, {"error": {"message": f"unknown path {self.path}"}})

    def do_POST(self) -> None:  # noqa: N802 (http.server naming)
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path == "/v1/images/edits" or self.path.startswith("/ai/run/"):
            head = f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode()
            form = {part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
                    for part in BytesParser(policy=HTTP).parsebytes(head + body).iter_parts()}
            if self.path == "/v1/images/edits":
                image = edit_picture(form["model"].decode(), form["prompt"].decode(), _load(form["image"]))
                self._send(200, {"data": [{"b64_json": _png(image)}], "usage": {"total_tokens": 0}})
            else:  # Cloudflare's format
                image = edit_picture(self.path.rsplit("/", 1)[1], form["prompt"].decode(), _load(form["input_image_0"]))
                self._send(200, {"result": {"image": _png(image)}, "success": True, "errors": []})
        elif self.path == "/v1beta/interactions":
            data = json.loads(body)
            request = next(p["text"] for p in data["input"] if p["type"] == "text")
            photo = next(p["data"] for p in data["input"] if p["type"] == "image")
            image = edit_picture(data["model"], request, _load(base64.b64decode(photo)))
            self._send(200, {"steps": [{"type": "model_output", "content": [
                {"type": "image", "mime_type": "image/png", "data": _png(image)}]}]})
        elif self.path == "/v1/chat/completions":
            data = json.loads(body)
            reply = judge_reply(data["messages"][-1]["content"])
            self._send(200, {"id": "stub", "object": "chat.completion", "created": 0,
                             "model": data["model"], "choices": [{
                                 "index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": reply}}]})
        else:
            self._send(404, {"error": {"message": f"unknown path {self.path}"}})

    def log_message(self, format: str, *args: object) -> None:  # quiet
        pass


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Fake image model and judge on http://127.0.0.1:{args.port}/v1 (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

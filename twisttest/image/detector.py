"""Counting everyday objects with YOLOX (Apache 2.0, from the OpenCV model zoo).

    python -m twisttest.image.detector --download

The 36 MB model file is fetched once and checked against a fixed fingerprint.
"""

from __future__ import annotations

import argparse
import hashlib
import threading
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "runs" / "image" / "models" / "object_detection_yolox_2022nov.onnx"
URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
       "object_detection_yolox/object_detection_yolox_2022nov.onnx")
SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
CLASSES = tuple("""person;bicycle;car;motorcycle;airplane;bus;train;truck;boat;traffic light;
fire hydrant;stop sign;parking meter;bench;bird;cat;dog;horse;sheep;cow;elephant;bear;zebra;giraffe;
backpack;umbrella;handbag;tie;suitcase;frisbee;skis;snowboard;sports ball;kite;baseball bat;
baseball glove;skateboard;surfboard;tennis racket;bottle;wine glass;cup;fork;knife;spoon;bowl;
banana;apple;sandwich;orange;broccoli;carrot;hot dog;pizza;donut;cake;chair;couch;potted plant;bed;
dining table;toilet;tv;laptop;mouse;remote;keyboard;cell phone;microwave;oven;toaster;sink;
refrigerator;book;clock;vase;scissors;teddy bear;hair drier;toothbrush""".replace("\n", "").split(";"))
SIZE = 640
CONFIDENCE = 0.40


class Detector:
    def __init__(self, path: Path = MODEL) -> None:
        import onnxruntime

        self._session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        grids, strides = [], []
        for stride in (8, 16, 32):
            n = SIZE // stride
            xv, yv = np.meshgrid(np.arange(n), np.arange(n))
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), stride))
        self._grid, self._stride = np.concatenate(grids), np.concatenate(strides)
        self._lock = threading.Lock()

    def find(self, image: np.ndarray) -> list[tuple[str, float, tuple[float, float]]]:
        """(name, confidence, centre) of each object in an RGB picture."""
        ratio = min(SIZE / image.shape[0], SIZE / image.shape[1])
        h, w = int(image.shape[0] * ratio), int(image.shape[1] * ratio)
        padded = np.full((SIZE, SIZE, 3), 114.0, np.float32)
        # The model was trained on blue-green-red pictures. (The zoo's own demo passes RGB, which
        # finds fewer objects and calls an orange an apple.)
        padded[:h, :w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)[..., ::-1]
        with self._lock:
            out = self._session.run(None, {self._input: padded.transpose(2, 0, 1)[None]})[0][0]
        centres = (out[:, :2] + self._grid) * self._stride
        sizes = np.exp(out[:, 2:4]) * self._stride
        scores = out[:, 4:5] * out[:, 5:]
        kind, best = scores.argmax(1), scores.max(1)
        keep = best >= CONFIDENCE
        centres, sizes, kind, best = centres[keep], sizes[keep], kind[keep], best[keep]
        if not len(best):
            return []
        boxes = np.concatenate([centres - sizes / 2, sizes], axis=1)
        chosen = cv2.dnn.NMSBoxesBatched(boxes.tolist(), best.tolist(), kind.tolist(), CONFIDENCE, 0.5)
        return [(CLASSES[kind[i]], float(best[i]),
                 (float(centres[i, 0] / ratio), float(centres[i, 1] / ratio)))
                for i in np.array(chosen).ravel()]


def download(path: Path = MODEL) -> Path:
    import httpx

    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == SHA256:
        return path
    data = httpx.get(URL, follow_redirects=True, timeout=120).raise_for_status().content
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("the downloaded model file does not match its expected fingerprint")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true", required=True)
    parser.parse_args(argv)
    print(f"ready: {download()}")


if __name__ == "__main__":
    main()

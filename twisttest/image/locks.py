"""One lock per name, so two threads never compute or write the same cached answer."""

from __future__ import annotations

import threading
from collections import defaultdict


class NamedLocks:
    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)

    def __getitem__(self, name: str) -> threading.Lock:
        with self._guard:
            return self._locks[name]

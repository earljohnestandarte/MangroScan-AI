from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from app.storage.base import ResultStore


class JsonLinesResultStore(ResultStore):
    """Append-only local store that can be replaced by a database implementation."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def record(self, item: dict[str, Any]) -> None:
        line = json.dumps(item, ensure_ascii=False, default=str, separators=(",", ":")) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

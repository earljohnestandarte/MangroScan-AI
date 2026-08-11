from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class ResultStore(ABC):
    @abstractmethod
    def record(self, item: dict[str, Any]) -> None:
        """Persist one inference record."""

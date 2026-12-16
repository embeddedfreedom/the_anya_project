"""Block 1: reader plugin contract (Section 5.1)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from core.object import Object


@dataclass
class PerceptionResult:
    frame_id: str
    timestamp: float
    objects: list[Object]
    degraded: bool = False
    errors: list[str] = field(default_factory=list)


class PerceptionPlugin(ABC):
    name: str
    version: str
    modalities: list[str]
    supported_domains: list[str]

    @abstractmethod
    def read(self, raw_input: Any, context: dict[str, Any]) -> PerceptionResult:
        """Convert raw input into new objects without mutating world or book."""

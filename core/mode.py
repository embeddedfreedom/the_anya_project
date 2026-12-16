"""Mode record (Section 18.3)."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Mode:
    id: str
    domain: str
    active_object_classes: list[str] = field(default_factory=list)
    action_schemas: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    entry_conditions: list[Any] = field(default_factory=list)
    exit_conditions: list[Any] = field(default_factory=list)
    fail_safe: str = ""
    allowed_transitions: list[str] = field(default_factory=list)

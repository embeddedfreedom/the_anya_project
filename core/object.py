"""Object record (Section 16.1).

``domain_state`` is required; ``space``, ``kinematics``, and ``material`` are
optional profile payloads.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Object:
    id: str
    class_name: str = "UNKNOWN"
    class_type: str = "object"  # object | agent | context_fact | hazard

    domain_state: dict[str, Any] = field(default_factory=dict)

    previous_id: str | None = None
    agent_id: str | None = None

    signature: dict[str, list[float] | None] = field(default_factory=dict)
    signature_valid: dict[str, bool] = field(default_factory=dict)

    space: dict[str, Any] | None = None
    kinematics: dict[str, Any] | None = None
    material: dict[str, Any] | None = None

    relations: dict[str, Any] = field(default_factory=dict)
    actions_allowed: list[str] = field(default_factory=list)
    salience: float = 0.0
    recognition_confidence: float = 1.0
    state: str = "KNOWN"  # KNOWN | UNKNOWN | DISPUTED | LOST

    intentions: list[dict[str, Any]] = field(default_factory=list)
    memory_links: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    attachments: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    last_accessed: float = 0.0

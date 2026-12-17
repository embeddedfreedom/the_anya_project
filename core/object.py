"""Object record (Section 16.1).

``domain_state`` is required; ``space``, ``kinematics``, and ``material`` are
optional profile payloads.
"""

from dataclasses import dataclass, field
from typing import Any

# Universal hardening bounds.
MAX_OBJECT_ID_LENGTH = 256
MAX_DOMAIN_STATE_KEYS = 4096
MAX_SIGNATURE_CHANNELS_PER_OBJECT = 256
MAX_RELATIONS_PER_OBJECT = 4096
MAX_ACTIONS_ALLOWED = 256
MAX_INTENTIONS_PER_OBJECT = 256
MAX_MEMORY_LINKS = 4096
MAX_CONSTRAINTS_PER_OBJECT = 256
MAX_ATTACHMENTS_PER_OBJECT = 256
MAX_METADATA_KEYS = 4096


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

    def __post_init__(self) -> None:
        # Hardening: clamp sizes to prevent unbounded growth.
        if not self.id:
            self.id = "unnamed_object"
        self.id = str(self.id)[:MAX_OBJECT_ID_LENGTH]
        if len(self.domain_state) > MAX_DOMAIN_STATE_KEYS:
            items = sorted(self.domain_state.items())[:MAX_DOMAIN_STATE_KEYS]
            self.domain_state = dict(items)
        if len(self.signature) > MAX_SIGNATURE_CHANNELS_PER_OBJECT:
            items = sorted(self.signature.items())[:MAX_SIGNATURE_CHANNELS_PER_OBJECT]
            self.signature = dict(items)
        if len(self.signature_valid) > MAX_SIGNATURE_CHANNELS_PER_OBJECT:
            items = sorted(self.signature_valid.items())[:MAX_SIGNATURE_CHANNELS_PER_OBJECT]
            self.signature_valid = dict(items)
        if len(self.relations) > MAX_RELATIONS_PER_OBJECT:
            items = sorted(self.relations.items())[:MAX_RELATIONS_PER_OBJECT]
            self.relations = dict(items)
        if len(self.actions_allowed) > MAX_ACTIONS_ALLOWED:
            self.actions_allowed = self.actions_allowed[:MAX_ACTIONS_ALLOWED]
        if len(self.intentions) > MAX_INTENTIONS_PER_OBJECT:
            self.intentions = self.intentions[:MAX_INTENTIONS_PER_OBJECT]
        if len(self.memory_links) > MAX_MEMORY_LINKS:
            self.memory_links = self.memory_links[:MAX_MEMORY_LINKS]
        if len(self.constraints) > MAX_CONSTRAINTS_PER_OBJECT:
            self.constraints = self.constraints[:MAX_CONSTRAINTS_PER_OBJECT]
        if len(self.attachments) > MAX_ATTACHMENTS_PER_OBJECT:
            self.attachments = self.attachments[:MAX_ATTACHMENTS_PER_OBJECT]
        if len(self.metadata) > MAX_METADATA_KEYS:
            items = sorted(self.metadata.items())[:MAX_METADATA_KEYS]
            self.metadata = dict(items)

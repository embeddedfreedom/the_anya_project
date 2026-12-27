# Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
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
MAX_AFFORDANCES_PER_OBJECT = 64
MAX_TRAJECTORY_POINTS = 1024
MAX_SUPERTYPE_LENGTH = 128


def _cap_mapping(mapping: dict[Any, Any], limit: int) -> dict[Any, Any]:
    """Keep at most ``limit`` entries without assuming comparable keys."""
    if len(mapping) <= limit:
        return mapping
    return dict(list(mapping.items())[:limit])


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

    # Block 1 hardening: semantic classes and affordances for real-world domains
    # (e.g., autonomous driving, robotics). These are generic — any domain may
    # use them or leave them empty.
    semantic_class: str | None = None  # e.g., "pedestrian", "vehicle", "obstacle", "resource"
    affordances: list[str] = field(default_factory=list)  # e.g., "can_move", "can_collide", "can_block"
    threat_level: float = 0.0  # 0.0 = harmless, 1.0 = critical
    predictability: float = 1.0  # 1.0 = fully predictable, 0.0 = completely erratic

    # Spatiotemporal generalization support.
    # supertype: the shared abstract type this object belongs to (e.g. "object",
    # "rigid_body", "agent").  Used by inductive generalisation to replace
    # specific class names with variables when generalising from taught instances.
    supertype: str | None = None
    # trajectory: time-ordered list of (t, space, kinematics) snapshots observed
    # for this object.  Capped at MAX_TRAJECTORY_POINTS.
    trajectory: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Hardening: clamp sizes to prevent unbounded growth.
        if not self.id:
            self.id = "unnamed_object"
        self.id = str(self.id)[:MAX_OBJECT_ID_LENGTH]
        self.domain_state = _cap_mapping(self.domain_state, MAX_DOMAIN_STATE_KEYS)
        self.signature = _cap_mapping(
            self.signature, MAX_SIGNATURE_CHANNELS_PER_OBJECT
        )
        self.signature_valid = _cap_mapping(
            self.signature_valid, MAX_SIGNATURE_CHANNELS_PER_OBJECT
        )
        self.relations = _cap_mapping(self.relations, MAX_RELATIONS_PER_OBJECT)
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
        self.metadata = _cap_mapping(self.metadata, MAX_METADATA_KEYS)
        if len(self.affordances) > MAX_AFFORDANCES_PER_OBJECT:
            self.affordances = self.affordances[:MAX_AFFORDANCES_PER_OBJECT]
        # Clamp threat and predictability to [0, 1].
        try:
            self.threat_level = max(0.0, min(1.0, float(self.threat_level)))
        except (TypeError, ValueError):
            self.threat_level = 0.0
        try:
            self.predictability = max(0.0, min(1.0, float(self.predictability)))
        except (TypeError, ValueError):
            self.predictability = 1.0
        # Cap trajectory length.
        if len(self.trajectory) > MAX_TRAJECTORY_POINTS:
            self.trajectory = self.trajectory[:MAX_TRAJECTORY_POINTS]
        # Cap supertype length.
        if self.supertype is not None:
            self.supertype = str(self.supertype)[:MAX_SUPERTYPE_LENGTH]

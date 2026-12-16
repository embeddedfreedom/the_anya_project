"""Block 3: Thought Copy (Section 7.1).

Deep-copies the world and assigns a new ``world_id`` with ``parent_world_id``
recorded. Conflict resolver (Section 7.4) is not implemented yet.
"""

import copy
from dataclasses import dataclass, field
from typing import Any

from core.object import Object


@dataclass
class WorldState:
    world_id: str
    step: int
    time_step: float
    domain: str
    time_model: str  # discrete | continuous | event
    mode: str
    objects: dict[str, Object]

    parent_world_id: str | None = None
    timestamp: float = 0.0
    agents: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)
    goals: list[Any] = field(default_factory=list)
    constraints: list[Any] = field(default_factory=list)
    attachments: dict[str, Any] = field(default_factory=dict)


def copy_world(world: WorldState, new_world_id: str | None = None) -> WorldState:
    """Return an independent deep copy with a new world identity."""
    copied = copy.deepcopy(world)
    copied.parent_world_id = world.world_id
    copied.world_id = new_world_id or f"{world.world_id}_copy"
    return copied

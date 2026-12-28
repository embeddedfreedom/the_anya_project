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
"""Block 3: Thought Copy (Sections 7.1 and 7.4).

Deep-copies the world and assigns a new ``world_id`` with ``parent_world_id``
recorded. Also hosts the conflict resolver: detects conflicts between
projected actions and the current world state, rejects or records them,
and traces the exact rule and values.

The conflict resolver is domain-agnostic: every domain registers its own
conflict rules (through ``ConflictResolver.register_rule`` or the domain
profile's ``conflict_rules`` list). The core contains no built-in rules.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

# Universal hardening bounds.
MAX_CONFLICT_RULES = 4096
MAX_CONFLICT_EVENTS = 1024
MAX_OBJECTS_PER_WORLD = 100000


@dataclass
class WorldState:
    world_id: str
    step: int
    time_step: float
    domain: str
    time_model: str  # discrete | continuous | event
    mode: str
    objects: dict[str, Any]

    parent_world_id: str | None = None
    timestamp: float = 0.0
    agents: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)
    goals: list[Any] = field(default_factory=list)
    constraints: list[Any] = field(default_factory=list)
    attachments: dict[str, Any] = field(default_factory=dict)
    deductions: list[dict[str, Any]] = field(default_factory=list)


def copy_world(world: WorldState, new_world_id: str | None = None) -> WorldState:
    """Return an independent deep copy with a new world identity."""
    copied = copy.deepcopy(world)
    copied.parent_world_id = world.world_id
    copied.world_id = new_world_id or f"{world.world_id}_copy"
    return copied


# ---------------------------------------------------------------------------
# Conflict resolver (Section 7.4)
# ---------------------------------------------------------------------------


@dataclass
class ConflictEvent:
    rule: str
    reason: str
    objects: list[str]
    values: dict[str, Any]
    severity: str  # hard | soft
    projected_world_id: str | None = None


@dataclass
class ConflictResolution:
    feasible: bool
    conflicts: list[ConflictEvent]
    confidence_penalty: float = 0.0


class ConflictResolver:
    """Detects and resolves conflicts over projected actions.

    The resolver is domain-neutral. Each domain registers its own conflict
    predicates (see ``DomainProfile.conflict_rules``). The resolution
    procedure is the same for all: detect, reject or record, trace the exact
    rule and values.
    """

    def __init__(self) -> None:
        # name -> predicate(world, a, b) -> bool
        self._conflict_rules: dict[str, Any] = {}
        # name -> resolution handler
        self._handlers: dict[str, Any] = {}

    def register_rule(self, name: str, predicate: Any) -> None:
        # Hardening: cap registered conflict rules.
        if len(self._conflict_rules) >= MAX_CONFLICT_RULES:
            return
        self._conflict_rules[name] = predicate

    def register_handler(self, name: str, handler: Any) -> None:
        self._handlers[name] = handler

    def resolve(
        self,
        world: WorldState,
        candidate: dict[str, Any],
        agent_id: str | None = None,
    ) -> ConflictResolution:
        """Run all registered conflict rules against the candidate.

        Returns a ConflictResolution with ``feasible=False`` if any hard
        conflict is found, and ``confidence_penalty`` for soft events.
        """
        # Hardening: bound object count per world copy.
        if len(world.objects) > MAX_OBJECTS_PER_WORLD:
            return ConflictResolution(
                feasible=False,
                conflicts=[
                    ConflictEvent(
                        rule="world_size_limit",
                        reason=f"world exceeds {MAX_OBJECTS_PER_WORLD} objects",
                        objects=[],
                        values={},
                        severity="hard",
                    )
                ],
                confidence_penalty=0.0,
            )
        conflicts: list[ConflictEvent] = []
        confidence_penalty = 0.0

        for name in sorted(self._conflict_rules):
            if len(conflicts) >= MAX_CONFLICT_EVENTS:
                break
            predicate = self._conflict_rules[name]
            try:
                triggered, reason, values = predicate(world, candidate, agent_id)
            except TypeError:
                # Legacy predicate signature: (world, candidate) -> (bool, reason)
                triggered, reason = predicate(world, candidate)  # type: ignore[misc]
                values = {}
            except Exception:
                continue

            if triggered:
                handler = self._handlers.get(name)
                severity = "hard"
                penalty = 0.0
                if handler is not None:
                    try:
                        result = handler(world, candidate, values)
                        if isinstance(result, dict):
                            severity = result.get("severity", "hard")
                            penalty = float(result.get("confidence_penalty", 0.0))
                    except Exception:
                        severity = "hard"

                conflict = ConflictEvent(
                    rule=name,
                    reason=reason,
                    objects=values.get("objects", []),
                    values=values,
                    severity=severity,
                )
                conflicts.append(conflict)
                confidence_penalty += penalty

        hard_conflicts = [c for c in conflicts if c.severity == "hard"]
        return ConflictResolution(
            feasible=len(hard_conflicts) == 0,
            conflicts=conflicts,
            confidence_penalty=confidence_penalty,
        )


def _obj_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def same_agent_two_actions(
    world: WorldState, candidate: dict[str, Any], agent_id: str | None
) -> tuple[bool, str, dict[str, Any]]:
    """Same agent cannot have two actions in one time step (Section 7.4)."""
    if agent_id is None:
        return False, "", {}
    # Check if another object with the same agent_id already has an action
    # projected in this candidate's context.
    for _oid, obj in world.objects.items():
        if _obj_field(obj, "agent_id") == agent_id:
            obj_actions = _obj_field(obj, "actions_allowed", [])
            if candidate.get("action") in obj_actions:
                return (
                    True,
                    f"agent {agent_id} already has an action this step",
                    {"objects": [candidate.get("agent_id", agent_id), _oid]},
                )
    return False, "", {}


# Block 3 hardening: continuous kinematic projection (Section 7.1).
# Advances object positions based on velocity over one time_step.
# Domain-neutral: any domain with kinematic objects (vehicles, pedestrians,
# robots) can use this during projection.
def project_kinematics(
    world: WorldState, time_step: float | None = None
) -> dict[str, tuple[float, float]]:
    """Project object positions forward by velocity over one time step.

    Returns a mapping of object_id -> (new_x, new_y) for objects that have
    kinematic data (position + velocity).  Objects without kinematics are
    unchanged and omitted from the result.

    The calculation is deterministic: new_position = position + velocity * dt.
    """
    dt = float(time_step) if time_step is not None else float(world.time_step)
    projections: dict[str, tuple[float, float]] = {}
    for oid, obj in world.objects.items():
        kin = getattr(obj, "kinematics", None) or {}
        pos = getattr(obj, "space", None) or {}
        velocity = kin.get("velocity")
        position = pos.get("position")
        if velocity is None or position is None:
            continue
        try:
            vx, vy = float(velocity[0]), float(velocity[1])
            px, py = float(position[0]), float(position[1])
        except (TypeError, ValueError, IndexError):
            continue
        projections[oid] = (px + vx * dt, py + vy * dt)
    return projections


def apply_kinematic_projection(
    world: WorldState, projections: dict[str, tuple[float, float]]
) -> None:
    """Apply kinematic projections to object space positions in place.

    Used during Thought Copy projection to advance objects forward in time
    without mutating the original world (caller applies to a copy).
    """
    for oid, (new_x, new_y) in projections.items():
        obj = world.objects.get(oid)
        if obj is None:
            continue
        space = getattr(obj, "space", None)
        if not isinstance(space, dict):
            space = {}
            obj.space = space
        space["position"] = [new_x, new_y]

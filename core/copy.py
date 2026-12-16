"""Block 3: Thought Copy (Sections 7.1 and 7.4).

Deep-copies the world and assigns a new ``world_id`` with ``parent_world_id``
recorded. Also hosts the conflict resolver: detects conflicts between
projected actions and the current world state, rejects or records them,
and traces the exact rule and values.

Conflict resolver is domain-agnostic: physical geometry conflicts
(rigid-rigid, rigid-deformable, same-agent, ego-vs-opponent, attached bodies)
and non-physical conflicts (double-booked resource, missed deadline,
dependency cycle) are handled through registered conflict rules.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any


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

    The resolver is domain-neutral. Physical domains register geometry
    rules; non-physical domains (scheduling, chess, Go) register their own
    conflict predicates. The resolution procedure is the same for all:
    detect, reject or record, trace the exact rule and values.
    """

    def __init__(self) -> None:
        # name -> predicate(world, a, b) -> bool
        self._conflict_rules: dict[str, Any] = {}
        # name -> resolution handler
        self._handlers: dict[str, Any] = {}

    def register_rule(self, name: str, predicate: Any) -> None:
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
        conflicts: list[ConflictEvent] = []
        confidence_penalty = 0.0

        for name in sorted(self._conflict_rules):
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


# ---------------------------------------------------------------------------
# Built-in conflict rules (domain-agnostic, overridable by profile)
# ---------------------------------------------------------------------------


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


def double_booked_resource(
    world: WorldState, candidate: dict[str, Any], agent_id: str | None
) -> tuple[bool, str, dict[str, Any]]:
    """Scheduling: a job cannot overlap another booking on the same resource."""
    if candidate.get("action") != "move":
        return False, "", {}
    resource = candidate.get("resource")
    start = candidate.get("start")
    duration = candidate.get("duration", 0)
    job_id = candidate.get("job_id")
    if resource is None or start is None:
        return False, "", {}

    finish = start + duration
    conflicting: list[str] = []
    for oid, obj in world.objects.items():
        state = _obj_field(obj, "domain_state", {})
        if oid == job_id:
            continue
        if state.get("resource") != resource:
            continue
        other_start = state.get("start", 0)
        other_duration = state.get("duration", 0)
        other_end = other_start + other_duration
        if start < other_end and other_start < finish:
            conflicting.append(oid)

    if conflicting:
        return (
            True,
            f"double-booked resource {resource} at t={start}..{finish}",
            {
                "objects": [job_id] + conflicting,
                "resource": resource,
                "start": start,
                "finish": finish,
                "conflicting_jobs": conflicting,
            },
        )
    return False, "", {}


def missed_deadline(
    world: WorldState, candidate: dict[str, Any], agent_id: str | None
) -> tuple[bool, str, dict[str, Any]]:
    """Scheduling: a job finishing after its deadline is infeasible."""
    if candidate.get("action") != "move":
        return False, "", {}
    state = world.objects.get(candidate.get("job_id", ""))
    if state is None:
        return False, "", {}
    domain_state = _obj_field(state, "domain_state", {})
    start = candidate.get("start", domain_state.get("start", 0))
    duration = candidate.get("duration", domain_state.get("duration", 0))
    deadline = domain_state.get("deadline")
    if deadline is None:
        return False, "", {}
    finish = start + duration
    if finish > deadline:
        return (
            True,
            f"missed deadline: finish t={finish} > deadline t={deadline}",
            {
                "objects": [candidate.get("job_id")],
                "job_id": candidate.get("job_id"),
                "deadline": deadline,
                "finish": finish,
            },
        )
    return False, "", {}


# Register built-in rules on a default resolver instance.
DEFAULT_RESOLVER = ConflictResolver()
DEFAULT_RESOLVER.register_rule("double_booked_resource", double_booked_resource)
DEFAULT_RESOLVER.register_rule("missed_deadline", missed_deadline)

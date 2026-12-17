"""Block 4: Modes and mode graph (Section 18.3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def validate_mode(mode: Any) -> None:
    mode_id = getattr(mode, "id", None) if not isinstance(mode, dict) else mode.get("id")
    if not mode_id:
        raise ValueError("mode id must be non-empty")
    transitions = (
        mode.get("allowed_transitions", []) if isinstance(mode, dict)
        else getattr(mode, "allowed_transitions", [])
    )
    if not isinstance(transitions, (list, tuple, set)):
        raise ValueError(f"mode {mode_id!r} allowed_transitions must be a sequence")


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


def _field(mode: Any, name: str, default: Any) -> Any:
    if isinstance(mode, dict):
        return mode.get(name, default)
    return getattr(mode, name, default)


def mode_graph(modes: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and return the profile's mode table."""
    result: dict[str, Any] = {}
    for mode_id, mode in (modes or {}).items():
        validate_mode(mode)
        result[str(mode_id)] = mode
        declared_id = _field(mode, "id", mode_id)
        if declared_id and str(declared_id) != str(mode_id):
            raise ValueError(
                f"mode key {mode_id!r} does not match record id {declared_id!r}"
            )
    for mode_id, mode in result.items():
        for target in _field(mode, "allowed_transitions", []) or []:
            if target not in result:
                raise ValueError(
                    f"mode {mode_id!r} transitions to unknown mode {target!r}"
                )
    return result


def reachable_modes(
    modes: dict[str, Any] | None,
    current_mode: str,
    fallback: list[str] | None = None,
) -> list[str]:
    """Deterministic traversal order starting with ``current_mode``.

    Uses ``allowed_transitions`` from the mode graph.  If the graph is absent
    or the current mode is not declared, the profile fallback order is used
    (each transition is still checked when a graph target exists).
    """
    graph = modes or {}
    current = graph.get(current_mode)
    if current is None:
        ordered = [current_mode]
        for name in fallback or []:
            if name not in ordered:
                ordered.append(name)
        return ordered

    ordered = [current_mode]
    queue = [current_mode]
    while queue:
        name = queue.pop(0)
        record = graph.get(name)
        if record is None:
            continue
        for target in _field(record, "allowed_transitions", []) or []:
            if target not in ordered and target in graph:
                ordered.append(target)
                queue.append(target)
    if fallback:
        for name in fallback:
            if name not in ordered and (not graph or name in graph):
                ordered.append(name)
    return ordered


def mode_constraint_ids(modes: dict[str, Any] | None, mode: str) -> list[str]:
    record = (modes or {}).get(mode)
    if record is None:
        return []
    return list(_field(record, "constraints", []) or [])


def mode_action_schemas(modes: dict[str, Any] | None, mode: str) -> list[str]:
    record = (modes or {}).get(mode)
    if record is None:
        return []
    return list(_field(record, "action_schemas", []) or [])

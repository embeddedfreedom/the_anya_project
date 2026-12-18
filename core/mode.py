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
"""Block 4: Modes and mode graph (Section 18.3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Universal hardening bounds.
MAX_MODES = 4096
MAX_TRANSITIONS_PER_MODE = 256
MAX_REACHABLE_MODES = 1024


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
    # Hardening: cap total modes.
    if modes is not None and len(modes) > MAX_MODES:
        raise ValueError(f"mode table exceeds {MAX_MODES} modes")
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
        transitions = _field(mode, "allowed_transitions", []) or []
        # Hardening: cap transitions per mode.
        if len(transitions) > MAX_TRANSITIONS_PER_MODE:
            transitions = transitions[:MAX_TRANSITIONS_PER_MODE]
        for target in transitions:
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
        return ordered[:MAX_REACHABLE_MODES]

    ordered = [current_mode]
    queue = [current_mode]
    visited = {current_mode}
    while queue:
        name = queue.pop(0)
        record = graph.get(name)
        if record is None:
            continue
        for target in _field(record, "allowed_transitions", []) or []:
            if target not in visited and target in graph:
                visited.add(target)
                ordered.append(target)
                queue.append(target)
                # Hardening: cap reachable modes.
                if len(ordered) >= MAX_REACHABLE_MODES:
                    return ordered
    if fallback:
        for name in fallback:
            if name not in ordered and (not graph or name in graph):
                ordered.append(name)
                if len(ordered) >= MAX_REACHABLE_MODES:
                    break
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

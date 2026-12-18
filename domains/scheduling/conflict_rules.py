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
"""Scheduling conflict rules registered with the generic ConflictResolver."""

from typing import Any

from core.copy import WorldState
from core.profile import ConflictRule


def _obj_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def double_booked_resource(
    world: WorldState, candidate: dict[str, Any], agent_id: str | None
) -> tuple[bool, str, dict[str, Any]]:
    """Scheduling: a job cannot overlap another booking on the same resource."""
    if candidate.get("action") != "move":
        return False, "", {}
    job_id = candidate.get("job_id")
    job_obj = world.objects.get(job_id) if job_id is not None else None
    job_state = _obj_field(job_obj, "domain_state", {}) if job_obj is not None else {}
    resource = candidate.get("resource", job_state.get("resource"))
    start = candidate.get("start", job_state.get("start"))
    duration = candidate.get("duration", job_state.get("duration", 0))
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


SCHEDULING_CONFLICT_RULES = [
    ConflictRule(
        name="double_booked_resource",
        predicate=double_booked_resource,
        description="a job cannot overlap another booking on the same resource",
    ),
    ConflictRule(
        name="missed_deadline",
        predicate=missed_deadline,
        description="a job finishing after its deadline is infeasible",
    ),
]

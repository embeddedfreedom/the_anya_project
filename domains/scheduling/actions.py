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
"""Scheduling action schemas: ``move`` (reassign slot) and ``stop`` (hold)."""

from typing import Any

from core.copy import WorldState

SUPPORTED_ACTIONS = ["move", "stop"]


def occupied_intervals(
    world: WorldState, resource: str, ignore_id: str
) -> list[tuple[int, int]]:
    intervals: list[tuple[int, int]] = []
    for obj in world.objects.values():
        state = obj.domain_state
        if obj.id == ignore_id or obj.class_name != "job":
            continue
        if state.get("status") == "stopped" or "start" not in state:
            continue
        if state["resource"] == resource:
            intervals.append((state["start"], state["start"] + state["duration"]))
    return sorted(intervals)


def earliest_start(
    world: WorldState, resource: str, duration: int, ignore_id: str
) -> int:
    t = 0
    for start, end in occupied_intervals(world, resource, ignore_id):
        if t + duration <= start:
            return t
        t = max(t, end)
    return t


def generate_candidates(world: WorldState, job_id: str) -> list[dict[str, Any]]:
    """Move the job to each resource at a few starts, plus stop."""
    job = world.objects[job_id]
    state = job.domain_state
    availability = world.context["resource_availability"]
    base_starts = {0, state["start"]}
    candidates: list[dict[str, Any]] = []

    for resource in sorted(availability):
        starts = set(base_starts)
        starts.add(earliest_start(world, resource, state["duration"], job_id))
        for start in sorted(starts):
            candidates.append(
                {
                    "action_id": f"move({job_id} -> {resource} @ t={start})",
                    "action": "move",
                    "job_id": job_id,
                    "resource": resource,
                    "start": start,
                }
            )

    candidates.append(
        {
            "action_id": f"stop({job_id})",
            "action": "stop",
            "job_id": job_id,
        }
    )
    return candidates


def apply_candidate(world: WorldState, candidate: dict[str, Any]) -> None:
    """Apply a scheduling action to a world (normally a Thought Copy)."""
    job = world.objects[candidate["job_id"]]
    if candidate["action"] == "move":
        job.domain_state["resource"] = candidate["resource"]
        job.domain_state["start"] = candidate["start"]
    elif candidate["action"] == "stop":
        job.domain_state["status"] = "stopped"
    else:
        raise ValueError(f"unsupported scheduling action: {candidate['action']!r}")

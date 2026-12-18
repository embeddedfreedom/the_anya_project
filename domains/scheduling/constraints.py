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
"""Scheduling constraints and their evaluation."""

from typing import Any

from core.constraint import Constraint
from core.copy import WorldState
from domains.scheduling.actions import occupied_intervals

CONSTRAINTS = [
    Constraint(
        id="c_completion",
        category="completion",
        weight=1.0,
        hard=True,
        source="domain",
        description="job must complete",
    ),
    Constraint(
        id="c_deadline",
        category="deadline",
        weight=1.0,
        hard=True,
        source="domain",
        description="job must finish by its deadline",
    ),
    Constraint(
        id="c_availability",
        category="availability",
        weight=1.0,
        hard=True,
        source="domain",
        description="job must fit within resource availability",
    ),
    Constraint(
        id="c_conflict",
        category="conflict",
        weight=1.0,
        hard=True,
        source="domain",
        description="job bookings must not overlap on a resource",
    ),
]

CONSTRAINT_BY_CATEGORY = {constraint.category: constraint for constraint in CONSTRAINTS}


def is_hard(constraint: Constraint, mode: str) -> bool:
    """Recovery mode relaxes the deadline to a soft constraint."""
    if mode == "recovery" and constraint.category == "deadline":
        return False
    return constraint.hard


def find_at_risk_job(world: WorldState) -> str | None:
    """First scheduled job whose current booking breaks a hard rule."""
    availability = world.context["resource_availability"]
    for obj in world.objects.values():
        state = obj.domain_state
        if obj.class_name != "job" or state.get("status") == "stopped":
            continue
        finish = state["start"] + state["duration"]
        available_until = availability.get(state["resource"], 0)
        if finish > state["deadline"] or finish > available_until:
            return obj.id
    return None


def evaluate_candidate(
    projected: WorldState, candidate: dict[str, Any], mode: str
) -> dict[str, Any]:
    """Check a projected state against the scheduling constraints."""
    job = projected.objects[candidate["job_id"]]
    state = job.domain_state
    availability = projected.context["resource_availability"]
    hard: list[str] = []
    soft: list[str] = []
    soft_score = 0.0
    soft_weight = 0.0
    total_weight = sum(float(c.weight) for c in CONSTRAINTS) or 1.0

    def record(category: str, message: str) -> None:
        nonlocal soft_weight
        constraint = CONSTRAINT_BY_CATEGORY[category]
        if is_hard(constraint, mode):
            hard.append(f"{category}: {message}")
        else:
            soft.append(f"{category}: {message}")
            soft_weight += float(constraint.weight)

    if state.get("status") == "stopped":
        record("completion", "job would not complete")
        record("deadline", "job would miss its deadline")
        soft_score = 100.0
        total_violation = 1.0 if hard else min(1.0, soft_weight / total_weight)
        return {
            "feasible": not hard,
            "hard_violations": hard,
            "soft_violations": soft,
            "soft_score": soft_score,
            "total_violation": total_violation,
            "cost": total_violation,
            "cost_breakdown": {
                "soft_violation": round(soft_weight / total_weight, 6),
                "soft_score": soft_score,
            },
        }

    finish = state["start"] + state["duration"]

    if finish > state["deadline"]:
        record("deadline", f"finish t={finish} > deadline t={state['deadline']}")
        if not is_hard(CONSTRAINT_BY_CATEGORY["deadline"], mode):
            soft_score += finish - state["deadline"]

    available_until = availability.get(state["resource"])
    if available_until is None:
        record("availability", f"resource {state['resource']} is unknown")
    elif finish > available_until:
        record(
            "availability",
            f"finish t={finish} > {state['resource']} available until t={available_until}",
        )

    for other_start, other_end in occupied_intervals(
        projected, state["resource"], candidate["job_id"]
    ):
        if state["start"] < other_end and other_start < finish:
            record(
                "conflict",
                f"overlaps booking {other_start}-{other_end} on {state['resource']}",
            )

    total_violation = (
        1.0 if hard else min(1.0, soft_weight / total_weight)
    )
    return {
        "feasible": not hard,
        "hard_violations": hard,
        "soft_violations": soft,
        "soft_score": soft_score,
        "total_violation": total_violation,
        "cost": total_violation,
        "cost_breakdown": {
            "soft_violation": round(soft_weight / total_weight, 6),
            "soft_score": soft_score,
        },
    }

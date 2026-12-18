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
"""Scheduling domain configuration and DomainProfile implementation."""

from typing import Any

from core.book import ObjectBook
from core.copy import WorldState
from core.goal import Goal
from core.profile import ActionSchema, DomainProfile
from domains.scheduling.actions import apply_candidate, generate_candidates
from domains.scheduling.conflict_rules import SCHEDULING_CONFLICT_RULES
from domains.scheduling.constraints import (
    CONSTRAINTS,
    evaluate_candidate,
    find_at_risk_job,
)
from domains.scheduling.fail_safe import freeze_schedule
from domains.scheduling.modes import MODES, fallback_modes
from domains.scheduling.objects import OBJECT_CLASSES
from domains.scheduling.reader import DEFAULT_RESOURCES, SchedulingReader

DEFAULT_AVAILABILITY = {"R1": 7, "R2": 12}


def make_book() -> ObjectBook:
    return ObjectBook(list(OBJECT_CLASSES))


def make_world(
    availability: dict[str, int] | None = None,
    jobs: list[dict[str, Any]] | None = None,
) -> WorldState:
    reader = SchedulingReader()
    result = reader.read(jobs, {"resources": DEFAULT_RESOURCES})
    objects = {obj.id: obj for obj in result.objects}
    return WorldState(
        world_id="world_0",
        parent_world_id=None,
        step=0,
        time_step=1.0,
        timestamp=0.0,
        domain="scheduling",
        time_model="event",
        mode="normal",
        objects=objects,
        agents={},
        context={
            "resource_availability": dict(availability or DEFAULT_AVAILABILITY),
            "reader_errors": result.errors,
        },
        goals=[
            Goal(
                id="goal_1",
                description="meet all hard deadlines",
                mode="normal",
                created_by="domain",
                success_condition="all jobs meet their deadlines",
            )
        ],
        constraints=list(CONSTRAINTS),
        attachments={},
    )


class SchedulingProfile(DomainProfile):
    """Minimal DomainProfile for the scheduling sanity slice (Section 18.6)."""

    def __init__(self) -> None:
        super().__init__(
            name="scheduling",
            state_schema={
                "fields": [
                    "id",
                    "name",
                    "resource",
                    "start",
                    "duration",
                    "deadline",
                    "dependencies",
                    "priority",
                    "status",
                ]
            },
            state_space="schedule",
            time_kind="event",
            signature_channels={},
            relation_vocabulary={},
            action_schemas=[
                ActionSchema(
                    name="move",
                    primitive="move",
                    parameters={"job_id": "ObjectId", "resource": "ResourceId", "start": "Time"},
                    supported_domains=["scheduling"],
                ),
                ActionSchema(
                    name="stop",
                    primitive="stop",
                    parameters={"job_id": "ObjectId"},
                    supported_domains=["scheduling"],
                ),
            ],
            conflict_rules=list(SCHEDULING_CONFLICT_RULES),
            policy_features={},
            teacher_predicates={},
            modes=dict(MODES),
            constraints=list(CONSTRAINTS),
            constraint_precedence=["deadline", "availability", "conflict", "completion"],
            fail_safe="freeze_schedule",
            configuration={"unknown_policy": "cautious"},
        )

    def make_book(self) -> ObjectBook:
        return make_book()

    def find_at_risk(self, world: WorldState) -> str | None:
        return find_at_risk_job(world)

    def generate_candidates(
        self, world: WorldState, object_id: str
    ) -> list[dict[str, Any]]:
        # The generic engine passes its current actor id. Scheduling has no
        # opponent agents; its single target is the at-risk job.
        if (
            object_id not in world.objects
            or world.objects[object_id].class_name != "job"
        ):
            at_risk = self.find_at_risk(world)
            if at_risk is None:
                return []
            object_id = at_risk
        return generate_candidates(world, object_id)

    def fallback_modes(self, current_mode: str) -> list[str]:
        return fallback_modes(current_mode)

    def evaluate_candidate(
        self, projected: WorldState, candidate: dict[str, Any], mode: str
    ) -> dict[str, Any]:
        return evaluate_candidate(projected, candidate, mode)

    def apply_candidate(self, world: WorldState, candidate: dict[str, Any]) -> None:
        apply_candidate(world, candidate)

    def invoke_fail_safe(self, world: WorldState) -> dict[str, Any]:
        return freeze_schedule(world)

    def constraint_is_hard(self, constraint: Any, mode: str) -> bool:
        from domains.scheduling.constraints import is_hard

        return is_hard(constraint, mode)

    def conflict_is_hard(self, conflict_event: Any, mode: str) -> bool:
        rule = (
            conflict_event.get("rule")
            if isinstance(conflict_event, dict)
            else getattr(conflict_event, "rule", None)
        )
        if rule == "missed_deadline" and mode == "recovery":
            return False
        return super().conflict_is_hard(conflict_event, mode)

    def goal_deadline_exceeded(
        self, goal: Any, candidate: dict[str, Any]
    ) -> bool:
        deadline = getattr(goal, "deadline", None)
        if deadline is None:
            return False
        start = candidate.get("start", 0)
        duration = candidate.get("duration", 0)
        return start + duration > deadline


PROFILE = SchedulingProfile()

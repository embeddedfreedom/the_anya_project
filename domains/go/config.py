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
"""Go domain configuration and DomainProfile implementation (Section 18.4).

Classical Go profile: no alpha-beta, no transposition tables, no opening
book, no tablebases. Thinking happens through recognition, Thought Copy
projection, constraint evaluation, and explainable trace.
"""

from typing import Any

from core.book import ObjectBook
from core.copy import WorldState
from core.goal import Goal
from core.profile import ActionSchema, DomainProfile
from domains.go.actions import apply_candidate, generate_candidates
from domains.go.constraints import CONSTRAINTS, evaluate_candidate
from domains.go.fail_safe import pass_or_resign
from domains.go.modes import MODES, fallback_modes
from domains.go.objects import OBJECT_CLASSES
from domains.go.reader import DEFAULT_INTERSECTIONS, GoReader


def make_book() -> ObjectBook:
    return ObjectBook(list(OBJECT_CLASSES))


def make_world(
    stones: list[dict[str, Any]] | None = None,
    intersections: list[str] | None = None,
) -> WorldState:
    reader = GoReader()
    result = reader.read(
        stones, {"intersections": intersections or DEFAULT_INTERSECTIONS}
    )
    objects = {obj.id: obj for obj in result.objects}
    return WorldState(
        world_id="world_0",
        parent_world_id=None,
        step=0,
        time_step=1.0,
        timestamp=0.0,
        domain="go",
        time_model="discrete",
        mode="normal",
        objects=objects,
        agents={},
        context={
            "side_to_move": "black",
            "intersections": intersections or DEFAULT_INTERSECTIONS,
            "reader_errors": result.errors,
        },
        goals=[
            Goal(
                id="goal_1",
                description="control more territory than opponent",
                mode="normal",
                created_by="domain",
                success_condition="more territory at game end",
            )
        ],
        constraints=list(CONSTRAINTS),
        attachments={},
    )


class GoProfile(DomainProfile):
    """DomainProfile for Go (Section 18.4)."""

    def __init__(self) -> None:
        super().__init__(
            name="go",
            state_schema={
                "fields": ["color", "point"],
            },
            state_space="grid",
            time_kind="discrete",
            signature_channels={},
            relation_vocabulary={},
            action_schemas=[
                ActionSchema(
                    name="move",
                    primitive="move",
                    parameters={
                        "stone_id": "ObjectId",
                        "color": "Color",
                        "point": "Point",
                    },
                    supported_domains=["go"],
                ),
            ],
            conflict_rules=[],
            policy_features={},
            teacher_predicates={},
            modes=dict(MODES),
            constraints=list(CONSTRAINTS),
            constraint_precedence=["legality"],
            fail_safe="pass_or_resign",
            configuration={
                "unknown_policy": "strict",
                "budget_ms": 1000,
            },
        )

    def make_book(self) -> ObjectBook:
        return make_book()

    def find_at_risk(self, world: WorldState) -> str | None:
        return None  # Go has no "at risk" concept in v1

    def generate_candidates(
        self, world: WorldState, agent_id: str
    ) -> list[dict[str, Any]]:
        return generate_candidates(world, agent_id)

    def fallback_modes(self, current_mode: str) -> list[str]:
        return fallback_modes(current_mode)

    def evaluate_candidate(
        self, projected: WorldState, candidate: dict[str, Any], mode: str
    ) -> dict[str, Any]:
        return evaluate_candidate(projected, candidate, mode)

    def apply_candidate(self, world: WorldState, candidate: dict[str, Any]) -> None:
        apply_candidate(world, candidate)

    def invoke_fail_safe(self, world: WorldState) -> dict[str, Any]:
        return pass_or_resign(world)


PROFILE = GoProfile()

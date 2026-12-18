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
"""AV domain configuration and DomainProfile implementation (Section 18.4).

Classical AV profile: no neural networks, no learned embeddings, no
gradient training. Shape/movement/acceleration channels use classical
Fourier/Hu-moment/finite-difference extraction from contours and
trajectories (core/signature.py).
"""

from typing import Any

from core.book import ObjectBook
from core.copy import WorldState
from core.goal import Goal
from core.profile import ActionSchema, DomainProfile, SignatureChannel
from domains.av.actions import apply_candidate, generate_candidates
from domains.av.constraints import CONSTRAINTS, evaluate_candidate
from domains.av.fail_safe import controlled_stop
from domains.av.modes import MODES, fallback_modes
from domains.av.objects import OBJECT_CLASSES
from domains.av.reader import AVReader


def make_book() -> ObjectBook:
    return ObjectBook(list(OBJECT_CLASSES))


def make_world(
    vehicles: list[dict[str, Any]] | None = None,
    pedestrians: list[dict[str, Any]] | None = None,
    traffic_lights: list[dict[str, Any]] | None = None,
    ego_id: str = "ego",
) -> WorldState:
    reader = AVReader()
    # Provide a sensible default scene when no arguments are given:
    # ego vehicle approaching an intersection with a red light,
    # a lead vehicle ahead, and a pedestrian near the curb.
    if vehicles is None and pedestrians is None and traffic_lights is None:
        vehicles = [
            {"id": "ego", "role": "ego", "position": [0.0, 0.0],
             "velocity": [12.0, 0.0], "speed_limit": 30.0},
            {"id": "lead", "role": "vehicle", "position": [8.0, 0.0],
             "velocity": [10.0, 0.0], "speed_limit": 30.0},
        ]
        pedestrians = [
            {"id": "ped_1", "position": [6.0, 3.0]},
        ]
        traffic_lights = [
            {"id": "tl_1", "position": [10.0, 0.0], "state": "red"},
        ]
        raw_input = {
            "vehicles": vehicles,
            "pedestrians": pedestrians,
            "traffic_lights": traffic_lights,
        }
    else:
        raw_input = None
        if vehicles is not None or pedestrians is not None or traffic_lights is not None:
            raw_input = {
                "vehicles": vehicles or [],
                "pedestrians": pedestrians or [],
                "traffic_lights": traffic_lights or [],
            }
    result = reader.read(raw_input, {})
    objects = {obj.id: obj for obj in result.objects}
    return WorldState(
        world_id="world_0",
        parent_world_id=None,
        step=0,
        time_step=0.1,
        timestamp=0.0,
        domain="av",
        time_model="continuous",
        mode="normal",
        objects=objects,
        agents={},
        context={
            "ego_id": ego_id,
            "speed_limit": 30.0,
            "reader_errors": result.errors,
        },
        goals=[
            Goal(
                id="goal_1",
                description="reach destination safely",
                mode="normal",
                created_by="domain",
                success_condition="destination reached without collision",
            )
        ],
        constraints=list(CONSTRAINTS),
        attachments={},
    )


class AVProfile(DomainProfile):
    """DomainProfile for AV (Section 18.4)."""

    def __init__(self) -> None:
        super().__init__(
            name="av",
            state_schema={
                "fields": ["color", "speed_limit", "status"],
            },
            state_space="metric",
            time_kind="continuous",
            signature_channels={
                "shape": SignatureChannel(name="shape", length=41, weight=1.0),
                "movement": SignatureChannel(name="movement", length=52, weight=1.0),
                "acceleration": SignatureChannel(name="acceleration", length=20, weight=1.0),
            },
            relation_vocabulary={},
            action_schemas=[
                ActionSchema(
                    name="move",
                    primitive="move",
                    parameters={
                        "vehicle_id": "ObjectId",
                        "velocity": "Vector2",
                        "duration": "Time",
                    },
                    supported_domains=["av"],
                ),
                ActionSchema(
                    name="rotate",
                    primitive="rotate",
                    parameters={
                        "vehicle_id": "ObjectId",
                        "axis": "Axis",
                        "angle": "Angle",
                    },
                    supported_domains=["av"],
                ),
                ActionSchema(
                    name="stop",
                    primitive="stop",
                    parameters={
                        "vehicle_id": "ObjectId",
                    },
                    supported_domains=["av"],
                ),
                ActionSchema(
                    name="mode_switch",
                    primitive="mode_switch",
                    parameters={
                        "current_mode": "Mode",
                        "target_mode": "Mode",
                    },
                    supported_domains=["av"],
                ),
            ],
            conflict_rules=[],
            policy_features={},
            teacher_predicates={},
            modes=dict(MODES),
            constraints=list(CONSTRAINTS),
            constraint_precedence=["safety", "comfort"],
            fail_safe="controlled_stop",
            configuration={
                "unknown_policy": "cautious",
                "budget_ms": 50,
                "inflation_radius": 2.0,
            },
        )

    def make_book(self) -> ObjectBook:
        return make_book()

    def find_at_risk(self, world: WorldState) -> str | None:
        """Find the ego vehicle if a collision is imminent.

        Checks all nearby objects within the collision margin and returns
        the ego id if any are too close.
        """
        from domains.av.actions import distance_between

        ego_id = world.context.get("ego_id", "ego")
        ego = world.objects.get(ego_id)
        if ego is None or ego.space is None:
            return None

        ego_pos = ego.space.get("position")
        if ego_pos is None:
            return None

        for oid, obj in world.objects.items():
            if oid == ego_id:
                continue
            pos = obj.space.get("position") if obj.space else None
            if pos is None:
                continue
            if distance_between(ego_pos, pos) < 3.0:  # imminent collision
                return ego_id
        return None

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
        return controlled_stop(world)


PROFILE = AVProfile()

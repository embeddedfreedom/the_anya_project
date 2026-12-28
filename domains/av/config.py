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
from domains.av.actions import (
    apply_candidate,
    distance_between,
    generate_candidates,
)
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
    destination: list[float] | None = None,
) -> WorldState:
    reader = AVReader()
    # Provide a sensible default scene when no arguments are given:
    # ego approaching a red light behind a slower lead vehicle, with a
    # pedestrian near the curb and a destination 20 m ahead.  The default
    # step (dt = 0.1 s) projects the ego into the lead vehicle's future
    # position and inside the red-light stop zone.
    if vehicles is None and pedestrians is None and traffic_lights is None:
        vehicles = [
            {"id": "ego", "role": "ego", "position": [0.0, 0.0],
             "velocity": [8.0, 0.0], "speed_limit": 30.0},
            {"id": "lead", "role": "vehicle", "position": [2.3, 0.0],
             "velocity": [4.0, 0.0], "speed_limit": 30.0},
        ]
        pedestrians = [
            {"id": "ped_1", "position": [4.0, 3.0]},
        ]
        traffic_lights = [
            {"id": "tl_1", "position": [4.5, 0.0], "state": "red"},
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
    dest = (
        [float(destination[0]), float(destination[1])]
        if destination is not None
        else [20.0, 0.0]
    )
    ego_object = objects.get(ego_id)
    initial_goal_distance = 20.0
    if (
        ego_object is not None
        and ego_object.space
        and ego_object.space.get("position") is not None
    ):
        ego_pos = ego_object.space["position"]
        initial_goal_distance = max(
            1.0,
            distance_between(
                (float(ego_pos[0]), float(ego_pos[1])),
                (dest[0], dest[1]),
            ),
        )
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
            "agent_id": f"agent_{ego_id}",
            "speed_limit": 30.0,
            "destination": dest,
            "initial_goal_distance": initial_goal_distance,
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

    def derive_relations(self, world: WorldState) -> int:
        """Recompute spatiotemporal relations from AV positions and velocities.

        Clears and recomputes ``approaches``, ``blocks``, and ``hits`` on the
        Thought Copy so deductions always see fresh geometric state:
        - ``approaches``: moving object heading toward a target within 50 m
          and 6 m lateral corridor offset.
        - ``blocks``: pedestrian or non-ego vehicle within 6 m of an
          ``intersection`` object.
        - ``hits``: collidable object within collision margin (2 m) of
          another object (excluding traffic lights).
        """
        from domains.av.constraints import COLLISION_MARGIN

        approach_range = 50.0
        lateral_margin = 6.0
        block_radius = 6.0
        updated = 0

        objects = list(world.objects.values())
        for obj in objects:
            if obj.relations is None:
                obj.relations = {}
            for key in ("approaches", "blocks", "hits"):
                obj.relations.pop(key, None)

        for a in objects:
            pos_a = a.space.get("position") if a.space else None
            if pos_a is None or a.class_name == "traffic_light":
                continue
            ax, ay = float(pos_a[0]), float(pos_a[1])
            vel_a = (a.kinematics or {}).get("velocity", (0.0, 0.0))
            vx, vy = float(vel_a[0]), float(vel_a[1])
            speed_a = (vx * vx + vy * vy) ** 0.5

            for b in objects:
                if b.id == a.id or b.class_name == "traffic_light":
                    continue
                pos_b = b.space.get("position") if b.space else None
                if pos_b is None:
                    continue
                bx, by = float(pos_b[0]), float(pos_b[1])
                dx, dy = bx - ax, by - ay
                dist = (dx * dx + dy * dy) ** 0.5

                # hits: physical contact within collision margin.
                if (
                    dist < COLLISION_MARGIN
                    and (
                        a.class_name == "vehicle"
                        or "can_collide" in (a.affordances or [])
                    )
                    and b.class_name != "intersection"
                ):
                    a.relations.setdefault("hits", []).append(b.id)
                    updated += 1

                # approaches: moving object heading toward a target object.
                if (
                    speed_a > 0.1
                    and 0.0 < dist <= approach_range
                    and abs(dy) <= lateral_margin
                    and (vx * dx + vy * dy) > 0.0
                ):
                    a.relations.setdefault("approaches", []).append(b.id)
                    updated += 1

                # blocks: pedestrian or non-ego vehicle inside intersection zone.
                if (
                    b.class_name == "intersection"
                    and a.class_name in ("pedestrian", "vehicle")
                    and a.id != (world.context or {}).get("ego_id", "ego")
                    and dist <= block_radius
                ):
                    a.relations.setdefault("blocks", []).append(b.id)
                    updated += 1

        return updated

    def apply_deduction_effect(
        self, world: WorldState, deduction: dict[str, Any]
    ) -> bool:
        """Apply an active (human-promoted) deduction to an AV Thought Copy.

        - ``STOPS_AT`` (or ``STOPS_AT::*``): stops the approaching vehicle
          (``obj_1``) and records ``must_yield_to`` toward ``obj_2``.
        - ``COLLISION`` (or ``COLLISION::*``): halts the colliding object
          (``obj_1``), marks ``status = "impact_stopped"``, and records
          ``impacted`` toward ``obj_2``.
        """
        name = str(deduction.get("concept", ""))
        objs = deduction.get("objects") or {}
        changed = False

        if name == "STOPS_AT" or name.startswith("STOPS_AT::"):
            ego = world.objects.get(objs.get("obj_1", ""))
            target_id = objs.get("obj_2")
            if ego is not None:
                if ego.kinematics is None:
                    ego.kinematics = {"velocity": (0.0, 0.0)}
                vel = ego.kinematics.get("velocity", (0.0, 0.0))
                if abs(float(vel[0])) > 1e-9 or abs(float(vel[1])) > 1e-9:
                    ego.kinematics["velocity"] = (0.0, 0.0)
                    changed = True
                if ego.domain_state.get("status") != "deduced_stop":
                    ego.domain_state["status"] = "deduced_stop"
                    changed = True
                if target_id:
                    if ego.relations is None:
                        ego.relations = {}
                    yields = ego.relations.setdefault("must_yield_to", [])
                    if target_id not in yields:
                        yields.append(target_id)
                        changed = True
            return changed

        if name == "COLLISION" or name.startswith("COLLISION::"):
            mover = world.objects.get(objs.get("obj_1", ""))
            target_id = objs.get("obj_2")
            if mover is not None:
                if mover.kinematics is None:
                    mover.kinematics = {"velocity": (0.0, 0.0)}
                vel = mover.kinematics.get("velocity", (0.0, 0.0))
                if abs(float(vel[0])) > 1e-9 or abs(float(vel[1])) > 1e-9:
                    mover.kinematics["velocity"] = (0.0, 0.0)
                    changed = True
                if mover.domain_state.get("status") != "impact_stopped":
                    mover.domain_state["status"] = "impact_stopped"
                    changed = True
                if target_id:
                    if mover.relations is None:
                        mover.relations = {}
                    impacted = mover.relations.setdefault("impacted", [])
                    if target_id not in impacted:
                        impacted.append(target_id)
                        changed = True
            return changed

        return False

    def active_agent_ids(self, world: WorldState) -> list[str]:
        """Ego plus other moving vehicles for the next projected step."""
        ego_id = (world.context or {}).get("ego_id", "ego")
        active: list[str] = []
        ego = world.objects.get(ego_id)
        if ego is not None and ego.agent_id:
            active.append(ego.agent_id)
        for oid in sorted(world.objects):
            if oid == ego_id:
                continue
            obj = world.objects[oid]
            if obj.class_name != "vehicle":
                continue
            velocity = (obj.kinematics or {}).get("velocity", (0.0, 0.0))
            try:
                moving = (
                    abs(float(velocity[0])) > 1e-9
                    or abs(float(velocity[1])) > 1e-9
                )
            except (TypeError, ValueError, IndexError):
                moving = False
            if not moving:
                continue
            agent = obj.agent_id or f"agent_{oid}"
            if agent not in active:
                active.append(agent)
        return active

    def predict_agent_action(
        self, world: WorldState, agent_id: str
    ) -> dict[str, Any] | None:
        """Project a moving non-ego vehicle forward at constant velocity."""
        ego_id = (world.context or {}).get("ego_id", "ego")
        for oid in sorted(world.objects):
            if oid == ego_id:
                continue
            obj = world.objects[oid]
            if obj.class_name != "vehicle":
                continue
            if (obj.agent_id or f"agent_{oid}") != agent_id:
                continue
            velocity = (obj.kinematics or {}).get("velocity", (0.0, 0.0))
            try:
                moving = (
                    abs(float(velocity[0])) > 1e-9
                    or abs(float(velocity[1])) > 1e-9
                )
            except (TypeError, ValueError, IndexError):
                moving = False
            if not moving:
                return None
            return {
                "action_id": f"continue({oid})",
                "action": "move",
                "vehicle_id": oid,
                "agent_id": agent_id,
                "basis": "constant_velocity",
                "confidence": 0.85,
            }
        return None

    def invoke_fail_safe(self, world: WorldState) -> dict[str, Any]:
        return controlled_stop(world)


PROFILE = AVProfile()

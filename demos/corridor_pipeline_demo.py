#!/usr/bin/env python3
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
"""End-to-end corridor pipeline demonstration and scenario fixtures.

This is a compact fixture -- not a reference domain -- used to exercise the
whole ANYA loop with small, readable scenarios:

    raw frame -> ReaderRegistry -> ObjectBook.classify -> Tracker.update
    -> WorldState -> ThoughtEngine.decide -> apply action
    -> advance every agent and world time -> next frame

Scenarios are selectable with ``--scenario`` (and in the visualiser):

* ``baseline``     -- red/green signal, lead vehicle, unknown debris.
* ``intersection`` -- perpendicular cross traffic; ego yields and resumes.
* ``blocked_lane`` -- stationary obstacle pulls clear; ego stops and resumes.
* ``overtaking``   -- slower lead; ego changes lane, passes, and returns.
* ``unavoidable``  -- obstacle already inside collision margin; fail-safe.

Reachable scenarios run until the ego reaches its destination (x=80m) or a
safety tick cap, rather than stopping at a fixed slice length.  The
``unavoidable`` scenario stops as soon as the fail-safe is invoked.

Run:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/corridor_pipeline_demo.py
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/corridor_pipeline_demo.py --scenario overtaking

The same scenario class drives ``demos/visualize_corridor.py`` and
``tests/test_e2e_pipeline.py``.
"""

from __future__ import annotations

import argparse
import copy
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.book import Concept, MatchResult, ObjectBook
from core.constraint import Constraint
from core.copy import WorldState
from core.engine import EngineConfig, ThoughtEngine
from core.goal import Goal
from core.memory import MemorySystem
from core.mode import Mode
from core.object import Object
from core.profile import ActionSchema, DomainProfile, SignatureChannel
from core.reader import PerceptionPlugin, PerceptionResult, ReaderRegistry
from core.tracking import Tracker
from trace.log import candidate_action

TIME_STEP = 0.1
CRUISE_SPEED = 8.0
LEAD_SLOW_SPEED = 4.0
CROSS_SPEED = 4.0
INTERSECTION_X = 40.0
INTERSECTION_YIELD_DISTANCE = 6.0
INTERSECTION_CONFLICT_ZONE = 6.0
INTERSECTION_CROSS_TOLERANCE = 3.0
BLOCKER_CLEAR_SPEED = 2.5
BLOCKER_CLEAR_TICK = 36
BLOCKER_SHOULDER_Y = 6.0
SPEED_LIMIT = 12.0
COLLISION_MARGIN = 2.0
LIGHT_STOP_ZONE = 5.0
DESTINATION_X = 80.0
DESTINATION = (DESTINATION_X, 0.0)
DEFAULT_MAX_TICKS = 400
DEFAULT_TICKS = DEFAULT_MAX_TICKS
GREEN_TICK = 40
PASSING_LANE_Y = 2.5
LANE_DISCIPLINE_WEIGHT = 0.003
TRACK_POSITION_GATE = 3.5

APPEARANCE = {
    "vehicle": [0.92, 0.79, 0.09],
    "signal": [0.11, 0.21, 0.88],
    "debris": [0.45, 0.45, 0.45],
}

ROLES = ("ego", "lead", "signal", "debris")
SCENARIO_NAMES = (
    "baseline",
    "intersection",
    "blocked_lane",
    "overtaking",
    "unavoidable",
)
SCENARIO_DESCRIPTIONS = {
    "baseline": "red/green signal, lead vehicle, unknown debris",
    "intersection": "red-light runner: ego green, cross traffic red; ego yields",
    "blocked_lane": "stationary obstacle pulls clear; ego stops and resumes",
    "overtaking": "slower lead; ego changes lane, passes, and returns",
    "unavoidable": "obstacle already inside collision margin; fail-safe",
}

CONSTRAINTS = [
    Constraint(
        id="collision_avoidance",
        category="safety",
        weight=1.0,
        hard=True,
        source="domain",
        description="ego must keep the collision margin from other objects",
    ),
    Constraint(
        id="red_light_stop",
        category="safety",
        weight=1.0,
        hard=True,
        source="domain",
        description="ego must not move inside a red signal stop zone",
    ),
    Constraint(
        id="navigation",
        category="navigation",
        weight=0.99,
        hard=False,
        source="domain",
        description="prefer progress toward the destination",
    ),
    Constraint(
        id="comfort",
        category="comfort",
        weight=0.01,
        hard=False,
        source="domain",
        description="minimize kinetic-energy proxy",
    ),
]

MODES: dict[str, Any] = {
    "normal": Mode(
        id="normal",
        domain="corridor",
        active_object_classes=["vehicle", "signal"],
        action_schemas=["move", "stop", "change_lane"],
        constraints=[
            "collision_avoidance",
            "red_light_stop",
            "navigation",
            "comfort",
        ],
        fail_safe="controlled_stop",
        allowed_transitions=["cautious"],
    ),
    "cautious": Mode(
        id="cautious",
        domain="corridor",
        active_object_classes=["vehicle", "signal"],
        action_schemas=["move", "stop", "change_lane"],
        constraints=[
            "collision_avoidance",
            "red_light_stop",
            "navigation",
            "comfort",
        ],
        fail_safe="controlled_stop",
        allowed_transitions=["normal"],
    ),
}


def _entity(
    pos: tuple[float, float],
    vel: tuple[float, float],
    agent_id: str | None = None,
    state: dict[str, Any] | None = None,
    appearance: str = "vehicle",
) -> dict[str, Any]:
    return {
        "pos": [float(pos[0]), float(pos[1])],
        "vel": [float(vel[0]), float(vel[1])],
        "agent_id": agent_id,
        "state": dict(state or {}),
        "appearance": appearance,
    }


@dataclass
class ScenarioSpec:
    name: str
    description: str
    entities: dict[str, dict[str, Any]]
    green_tick: int | None = None
    lane_ys: tuple[float, ...] | None = None
    intersection_x: float | None = None
    blocker_clear_tick: int | None = None
    destination: tuple[float, float] = DESTINATION
    max_ticks: int = DEFAULT_MAX_TICKS


def make_scenario_spec(name: str) -> ScenarioSpec:
    if name not in SCENARIO_NAMES:
        raise ValueError(
            f"unknown corridor scenario {name!r}; choose from {SCENARIO_NAMES}"
        )
    vehicle_state = {"status": "moving", "speed_limit": SPEED_LIMIT}
    stopped_state = {"status": "stopped", "speed_limit": SPEED_LIMIT}
    if name == "baseline":
        return ScenarioSpec(
            name=name,
            description=SCENARIO_DESCRIPTIONS[name],
            entities={
                "ego": _entity(
                    (0.0, 0.0), (CRUISE_SPEED, 0.0), "agent_ego", vehicle_state
                ),
                "lead": _entity(
                    (30.0, 0.0),
                    (CRUISE_SPEED, 0.0),
                    "agent_lead",
                    vehicle_state,
                ),
                "signal": _entity(
                    (26.0, 0.0),
                    (0.0, 0.0),
                    None,
                    {"state": "red"},
                    "signal",
                ),
                "debris": _entity(
                    (14.0, 7.0), (0.0, 0.0), None, {}, "debris"
                ),
            },
            green_tick=GREEN_TICK,
            max_ticks=250,
        )
    if name == "intersection":
        return ScenarioSpec(
            name=name,
            description=SCENARIO_DESCRIPTIONS[name],
            entities={
                "ego": _entity(
                    (0.0, 0.0), (CRUISE_SPEED, 0.0), "agent_ego", vehicle_state
                ),
                "cross_vehicle": _entity(
                    (INTERSECTION_X, -18.8),
                    (0.0, CROSS_SPEED),
                    "agent_cross",
                    vehicle_state,
                ),
                # Ego has a green light. Cross traffic has a red light, but
                # the cross vehicle ignores it (red-light runner). The
                # "controls" field keeps the red cross signal from applying
                # the ego red-light constraint.
                "ego_signal": _entity(
                    (32.0, 5.0),
                    (0.0, 0.0),
                    None,
                    {"state": "green", "controls": "ego"},
                    "signal",
                ),
                "cross_signal": _entity(
                    (44.0, 6.0),
                    (0.0, 0.0),
                    None,
                    {"state": "red", "controls": "cross"},
                    "signal",
                ),
            },
            intersection_x=INTERSECTION_X,
            max_ticks=250,
        )
    if name == "blocked_lane":
        return ScenarioSpec(
            name=name,
            description=SCENARIO_DESCRIPTIONS[name],
            entities={
                "ego": _entity(
                    (0.0, 0.0), (CRUISE_SPEED, 0.0), "agent_ego", vehicle_state
                ),
                "blocker": _entity(
                    (20.0, 0.0),
                    (0.0, 0.0),
                    "agent_blocker",
                    stopped_state,
                ),
            },
            blocker_clear_tick=BLOCKER_CLEAR_TICK,
            max_ticks=300,
        )
    if name == "overtaking":
        return ScenarioSpec(
            name=name,
            description=SCENARIO_DESCRIPTIONS[name],
            entities={
                "ego": _entity(
                    (0.0, 0.0), (CRUISE_SPEED, 0.0), "agent_ego", vehicle_state
                ),
                "lead": _entity(
                    (14.0, 0.0),
                    (LEAD_SLOW_SPEED, 0.0),
                    "agent_lead",
                    vehicle_state,
                ),
            },
            lane_ys=(0.0, PASSING_LANE_Y),
            max_ticks=220,
        )
    # unavoidable
    return ScenarioSpec(
        name=name,
        description=SCENARIO_DESCRIPTIONS[name],
        entities={
            "ego": _entity(
                (0.0, 0.0), (CRUISE_SPEED, 0.0), "agent_ego", vehicle_state
            ),
            "obstacle": _entity(
                (1.5, 0.0),
                (0.0, 0.0),
                "agent_obstacle",
                stopped_state,
            ),
        },
        max_ticks=10,
    )


def _position(obj: Any) -> tuple[float, float] | None:
    if obj is None or obj.space is None:
        return None
    pos = obj.space.get("position")
    if pos is None:
        return None
    return float(pos[0]), float(pos[1])


def _velocity(obj: Any) -> tuple[float, float]:
    if obj is None or obj.kinematics is None:
        return 0.0, 0.0
    vel = obj.kinematics.get("velocity", (0.0, 0.0))
    return float(vel[0]), float(vel[1])


def _speed(obj: Any) -> float:
    vx, vy = _velocity(obj)
    return (vx * vx + vy * vy) ** 0.5


def distance_between(a: tuple[float, float], b: tuple[float, float]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def _ego_of(world: WorldState) -> Any:
    ego_id = (world.context or {}).get("ego_id")
    if isinstance(ego_id, str):
        obj = world.objects.get(ego_id)
        if obj is not None:
            return obj
    agent_id = (world.context or {}).get("agent_id")
    if isinstance(agent_id, str):
        for obj in world.objects.values():
            if getattr(obj, "agent_id", None) == agent_id:
                return obj
    return None


def _ego_reached_destination(
    world: WorldState, destination: tuple[float, float] = DESTINATION
) -> bool:
    ego = _ego_of(world)
    pos = _position(ego)
    if pos is None:
        return False
    return (
        pos[0] >= float(destination[0]) - 1e-6
        and abs(pos[1] - float(destination[1])) <= 0.5
    )


def generate_candidates(world: WorldState, agent_id: str) -> list[dict[str, Any]]:
    ego = _ego_of(world)
    if ego is None:
        return []
    ego_id = ego.id
    candidates = [
        {
            "action_id": f"move({ego_id})",
            "action": "move",
            "vehicle_id": ego_id,
            "agent_id": agent_id,
        },
        {
            "action_id": f"stop({ego_id})",
            "action": "stop",
            "vehicle_id": ego_id,
            "agent_id": agent_id,
        },
    ]
    lane_ys = (world.context or {}).get("lane_ys")
    if lane_ys and len(lane_ys) >= 2:
        pos = _position(ego)
        if pos is not None:
            current_y = pos[1]
            lanes = [float(value) for value in lane_ys]
            nearest = min(
                range(len(lanes)), key=lambda index: abs(lanes[index] - current_y)
            )
            other = [
                index for index in range(len(lanes)) if index != nearest
            ]
            target_index = min(
                other, key=lambda index: abs(lanes[index] - current_y)
            )
            target_y = lanes[target_index]
            candidates.append(
                {
                    "action_id": f"change_lane({ego_id})",
                    "action": "change_lane",
                    "vehicle_id": ego_id,
                    "agent_id": agent_id,
                    "target_y": target_y,
                }
            )
    return candidates


def apply_candidate(world: WorldState, candidate: dict[str, Any]) -> bool:
    action = str(candidate.get("action", ""))
    object_id = candidate.get("vehicle_id") or candidate.get("object_id")
    if not object_id:
        object_id = (world.context or {}).get("ego_id")
    obj = world.objects.get(str(object_id))
    if obj is None or obj.space is None:
        return False
    pos = _position(obj)
    if pos is None:
        return False
    if obj.kinematics is None:
        obj.kinematics = {}

    if action == "stop":
        obj.kinematics["velocity"] = (0.0, 0.0)
        obj.domain_state["status"] = "stopped"
        return True

    if action in ("move", "change_lane"):
        vx, vy = _velocity(obj)
        if (vx * vx + vy * vy) ** 0.5 < 1e-9:
            cruise = float((world.context or {}).get("cruise_speed", CRUISE_SPEED))
            vx, vy = cruise, 0.0
            obj.kinematics["velocity"] = (vx, vy)
        dt = float(world.time_step)
        if action == "change_lane":
            target = candidate.get("target_y")
            if target is None:
                target = candidate.get("lane_y")
            if target is None:
                return False
            try:
                target_y = float(target)
            except (TypeError, ValueError):
                return False
            obj.space["position"] = (pos[0] + vx * dt, target_y)
            obj.kinematics["velocity"] = (vx, 0.0)
            obj.domain_state["status"] = "moving"
            obj.domain_state["lane_y"] = target_y
            return True
        obj.space["position"] = (pos[0] + vx * dt, pos[1] + vy * dt)
        obj.domain_state["status"] = "moving"
        return True

    return False


def predict_agent_action(world: WorldState, agent_id: str) -> dict[str, Any] | None:
    """Non-ego vehicles continue at constant velocity during projection."""
    for oid in sorted(world.objects):
        obj = world.objects[oid]
        if getattr(obj, "agent_id", None) != agent_id:
            continue
        if obj.class_name != "vehicle":
            return None
        if _speed(obj) <= 1e-9:
            return {
                "action_id": f"stop({oid})",
                "action": "stop",
                "vehicle_id": oid,
                "agent_id": agent_id,
                "basis": "stationary",
                "confidence": 0.95,
            }
        return {
            "action_id": f"move({oid})",
            "action": "move",
            "vehicle_id": oid,
            "agent_id": agent_id,
            "basis": "constant_velocity",
            "confidence": 0.9,
        }
    return None


def active_agent_ids(world: WorldState) -> list[str]:
    agents: list[str] = []
    for oid in sorted(world.objects):
        obj = world.objects[oid]
        if obj.class_name != "vehicle":
            continue
        agent = getattr(obj, "agent_id", None)
        if agent and agent not in agents:
            agents.append(str(agent))
    return agents


def evaluate_candidate(
    projected: WorldState,
    candidate: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    hard: list[str] = []
    soft: list[str] = []
    ego = _ego_of(projected)
    if ego is None:
        hard.append("safety: ego vehicle not found")
        return {
            "feasible": False,
            "hard_violations": hard,
            "soft_violations": soft,
            "total_violation": 1.0,
            "cost": 1.0,
        }
    ego_xy = _position(ego)
    if ego_xy is None:
        hard.append("safety: ego position unknown")
        return {
            "feasible": False,
            "hard_violations": hard,
            "soft_violations": soft,
            "total_violation": 1.0,
            "cost": 1.0,
        }

    ego_speed = _speed(ego)
    action = str(candidate.get("action", ""))
    moving_action = action in ("move", "change_lane")
    intersection_x = (projected.context or {}).get("intersection_x")

    # Collision margin against every non-ego physical object. Signals are
    # roadside context facts and do not count as collision bodies here.
    for oid in sorted(projected.objects):
        if oid == ego.id:
            continue
        obj = projected.objects[oid]
        if obj.class_name == "signal":
            continue
        pos = _position(obj)
        if pos is None:
            continue
        dist = distance_between(ego_xy, pos)
        if dist < COLLISION_MARGIN:
            hard.append(
                f"safety: collision with {oid} at distance {dist:.2f}m "
                f"(margin {COLLISION_MARGIN}m)"
            )

    # At a signalised intersection, approach defensively: stop before the
    # stop line while a crossing vehicle is near the conflict zone, even if
    # the crossing vehicle is running its red light. This gives a clear
    # safety gap instead of stopping only when the collision margin is
    # already nearly touched.
    if moving_action and intersection_x is not None:
        stop_line = float(intersection_x) - INTERSECTION_YIELD_DISTANCE
        for oid in sorted(projected.objects):
            if oid == ego.id:
                continue
            obj = projected.objects[oid]
            if obj.class_name != "vehicle":
                continue
            pos = _position(obj)
            if pos is None:
                continue
            vel = _velocity(obj)
            if abs(pos[0] - float(intersection_x)) > INTERSECTION_CROSS_TOLERANCE:
                continue
            if abs(pos[1]) > INTERSECTION_CONFLICT_ZONE:
                continue
            if abs(vel[1]) <= abs(vel[0]):
                continue
            if ego_xy[0] > stop_line:
                hard.append(
                    f"safety: collision risk with {oid} at intersection "
                    f"x={float(intersection_x):.1f}m "
                    "(cross traffic ignored its red signal)"
                )

    # A forward-moving candidate is forbidden while the projected ego is
    # inside the stop zone of a red signal. Stopping there stays feasible.
    for oid in sorted(projected.objects):
        obj = projected.objects[oid]
        if obj.class_name != "signal":
            continue
        controls = str(obj.domain_state.get("controls", "ego"))
        if controls not in ("ego", "all"):
            continue
        pos = _position(obj)
        if pos is None:
            continue
        dist = distance_between(ego_xy, pos)
        if dist >= LIGHT_STOP_ZONE:
            continue
        state = str(obj.domain_state.get("state", "red"))
        if state == "red" and moving_action and ego_speed > 1e-9:
            hard.append(
                f"safety: red signal {oid} at distance {dist:.2f}m (must stop)"
            )
        elif state == "yellow" and moving_action and ego_speed > 1e-9:
            soft.append(f"comfort: yellow signal {oid} at distance {dist:.2f}m")

    context = projected.context or {}
    destination = context.get("destination", [DESTINATION_X, 0.0])
    dest_x = float(destination[0])
    dest_y = float(destination[1]) if len(destination) > 1 else 0.0
    remaining = distance_between(ego_xy, (dest_x, dest_y))
    initial = float(
        context.get("initial_goal_distance", DESTINATION_X) or DESTINATION_X
    )
    progress_ratio = max(0.0, min(1.0, remaining / max(initial, 1.0)))
    soft.append(f"navigation: remaining {remaining:.2f}m")

    comfort_ratio = 0.0
    if SPEED_LIMIT > 0.0:
        comfort_ratio = max(0.0, min(1.0, (ego_speed / SPEED_LIMIT) ** 2))
    if comfort_ratio > 0.25:
        soft.append(f"comfort: high speed {ego_speed:.1f}m/s")

    lane_penalty = 0.0
    lane_ys = context.get("lane_ys")
    if lane_ys:
        lanes = [float(value) for value in lane_ys]
        offset = abs(ego_xy[1] - dest_y)
        max_offset = max(1.0, max(abs(value - dest_y) for value in lanes))
        if offset > 1e-9:
            lane_penalty = LANE_DISCIPLINE_WEIGHT * min(1.0, offset / max_offset)
            soft.append(f"navigation: off destination lane by {offset:.2f}m")

    progress_cost = 0.99 * progress_ratio
    comfort_cost = 0.01 * comfort_ratio
    cost = round(
        min(1.0, progress_cost + comfort_cost + lane_penalty), 6
    )

    feasible = len(hard) == 0
    return {
        "feasible": feasible,
        "hard_violations": hard,
        "soft_violations": soft,
        "soft_score": cost,
        "total_violation": 0.0 if feasible else 1.0,
        "cost": cost,
        "cost_breakdown": {
            "navigation": round(progress_cost, 6),
            "comfort": round(comfort_cost, 6),
            "lane_discipline": round(lane_penalty, 6),
        },
    }


def controlled_stop(world: WorldState) -> dict[str, Any]:
    ego = _ego_of(world)
    if ego is not None and ego.kinematics is not None:
        ego.kinematics["velocity"] = (0.0, 0.0)
        ego.domain_state["status"] = "stopped"
    ego_id = ego.id if ego is not None else (world.context or {}).get("ego_id", "ego")
    return {
        "invoked": True,
        "hook": "controlled_stop",
        "result": "controlled_stop",
        "message": "controlled stop in lane; human handover required",
        "ego_id": ego_id,
    }


def make_goal() -> Goal:
    return Goal(
        id="goal_reach_destination",
        description="drive safely to destination x=80",
        mode="normal",
        created_by="domain",
        success_condition="destination reached without collision",
    )


class CorridorProfile(DomainProfile):
    def __init__(self) -> None:
        super().__init__(
            name="corridor",
            state_schema={"fields": ["status", "speed_limit", "state"]},
            state_space="metric",
            time_kind="continuous",
            signature_channels={
                "shape": SignatureChannel(name="shape", length=3, weight=1.0),
            },
            relation_vocabulary={},
            action_schemas=[
                ActionSchema(
                    name="move",
                    primitive="move",
                    parameters={"vehicle_id": "ObjectId"},
                    supported_domains=["corridor"],
                ),
                ActionSchema(
                    name="stop",
                    primitive="stop",
                    parameters={"vehicle_id": "ObjectId"},
                    supported_domains=["corridor"],
                ),
                ActionSchema(
                    name="change_lane",
                    primitive="change_lane",
                    parameters={"vehicle_id": "ObjectId"},
                    supported_domains=["corridor"],
                ),
            ],
            conflict_rules=[],
            policy_features={},
            teacher_predicates={},
            modes=dict(MODES),
            constraints=list(CONSTRAINTS),
            constraint_precedence=["safety", "contextual", "navigation", "comfort"],
            fail_safe="controlled_stop",
            configuration={
                "unknown_policy": {
                    "mode": "cautious",
                    "inflation_radius": 1.0,
                    "max_unknown_fraction": 0.5,
                    "on_critical_unknown": "fail_safe",
                },
                "abandonment_threshold": 0.8,
            },
        )

    def generate_candidates(self, world: WorldState, agent_id: str) -> list[dict[str, Any]]:
        return generate_candidates(world, agent_id)

    def apply_candidate(self, world: WorldState, candidate: dict[str, Any]) -> bool:
        return apply_candidate(world, candidate)

    def active_agent_ids(self, world: WorldState) -> list[str]:
        return active_agent_ids(world)

    def predict_agent_action(
        self, world: WorldState, agent_id: str
    ) -> dict[str, Any] | None:
        return predict_agent_action(world, agent_id)

    def evaluate_candidate(
        self, projected: WorldState, candidate: dict[str, Any], mode: str
    ) -> dict[str, Any]:
        return evaluate_candidate(projected, candidate, mode)

    def invoke_fail_safe(self, world: WorldState) -> dict[str, Any]:
        return controlled_stop(world)

    def fallback_modes(self, current_mode: str) -> list[str]:
        return ["normal", "cautious"]

    def is_terminal(self, world: WorldState) -> bool:
        destination = (world.context or {}).get("destination", [DESTINATION_X, 0.0])
        if len(destination) > 1:
            dest = (float(destination[0]), float(destination[1]))
        else:
            dest = (float(destination[0]), 0.0)
        return _ego_reached_destination(world, dest)


PROFILE = CorridorProfile()


class CorridorReader(PerceptionPlugin):
    """Raw sensor frame -> UNKNOWN objects carrying shape signatures.

    The reader deliberately does not assign class labels. The caller runs
    ObjectBook.classify() over the detections before tracking, so tracks and
    re-acquisition carry the recognized labels.
    """

    name = "corridor_reader"
    version = "1.0"
    modalities = ["structured", "visual"]
    supported_domains = ["corridor"]

    def read(self, raw_input: Any, context: dict[str, Any]) -> PerceptionResult:
        try:
            if not isinstance(raw_input, dict):
                raise ValueError("raw input must be a dict")
            frame_id = str(raw_input.get("frame_id", "frame_0"))
            timestamp = float(raw_input.get("timestamp", 0.0))
            objects: list[Object] = []
            for det in raw_input.get("detections", []) or []:
                features = det.get("features") or {}
                shape = features.get("shape")
                signature: dict[str, list[float] | None] = {}
                signature_valid: dict[str, bool] = {}
                if isinstance(shape, (list, tuple)):
                    signature["shape"] = [float(v) for v in shape]
                    signature_valid["shape"] = True
                else:
                    signature["shape"] = None
                    signature_valid["shape"] = False
                position = det.get("position", [0.0, 0.0])
                velocity = det.get("velocity", [0.0, 0.0])
                obj = Object(
                    id=str(det.get("raw_id", f"raw_{len(objects)}")),
                    class_name="UNKNOWN",
                    class_type="object",
                    domain_state=dict(det.get("state") or {}),
                    agent_id=det.get("agent_id"),
                    signature=signature,
                    signature_valid=signature_valid,
                    space={"position": (float(position[0]), float(position[1]))},
                    kinematics={"velocity": (float(velocity[0]), float(velocity[1]))},
                    state="UNKNOWN",
                    recognition_confidence=0.0,
                )
                role = det.get("role")
                if role:
                    obj.metadata["role"] = role
                objects.append(obj)
            return PerceptionResult(
                frame_id=frame_id,
                timestamp=timestamp,
                objects=objects,
                degraded=False,
                errors=[],
            )
        except Exception as exc:  # pragma: no cover - degraded path
            return PerceptionResult(
                frame_id="error",
                timestamp=0.0,
                objects=[],
                degraded=True,
                errors=[f"{type(exc).__name__}: {exc}"],
            )


def make_book() -> ObjectBook:
    return ObjectBook(
        [
            Concept(
                name="vehicle",
                class_type="object",
                source="human_taught",
                allowed_actions=["move", "stop", "change_lane"],
                signature_templates={"shape": [0.9, 0.8, 0.1]},
                signature_valid={"shape": True},
                signature_weights={"shape": 1.0},
                distance_threshold=0.3,
                min_confidence=0.5,
            ),
            Concept(
                name="signal",
                class_type="context_fact",
                source="human_taught",
                allowed_actions=[],
                signature_templates={"shape": [0.1, 0.2, 0.9]},
                signature_valid={"shape": True},
                signature_weights={"shape": 1.0},
                distance_threshold=0.3,
                min_confidence=0.5,
            ),
        ]
    )


def classify_objects(
    book: ObjectBook,
    objects: list[Any],
    memory: MemorySystem,
    frame_id: str,
) -> dict[int, MatchResult]:
    """Classify detections through the Object Book before tracking.

    Returns a map keyed by object identity so the caller can attach match
    statuses to the tracked objects without losing the raw detection id.
    """
    results: dict[int, MatchResult] = {}
    for obj in objects:
        result = book.classify(
            obj,
            memory=memory,
            domain="corridor",
            episode_id=frame_id,
            decision_trace_id=None,
        )
        results[id(obj)] = result
        if result.status == "MATCH" and result.concept is not None:
            obj.class_name = result.concept.name
            obj.class_type = result.concept.class_type
            obj.state = "KNOWN"
            obj.recognition_confidence = float(result.confidence)
            obj.actions_allowed = list(result.concept.allowed_actions)
        elif result.status == "DISPUTED":
            obj.class_name = "UNKNOWN"
            obj.state = "DISPUTED"
            obj.recognition_confidence = 0.0
            obj.actions_allowed = []
        else:
            obj.class_name = "UNKNOWN"
            obj.state = "UNKNOWN"
            obj.recognition_confidence = 0.0
            obj.actions_allowed = []
    return results


class CorridorSimulator:
    """Ground-truth simulator that renders raw sensor frames for a spec."""

    def __init__(
        self,
        spec: ScenarioSpec,
        green_tick: int | None = None,
    ) -> None:
        self.spec = spec
        self.green_tick = spec.green_tick if green_tick is None else green_tick
        self.role_order = list(spec.entities.keys())
        self.truth = copy.deepcopy(spec.entities)

    def render(self, tick: int, timestamp: float) -> dict[str, Any]:
        detections: list[dict[str, Any]] = []
        for index, role in enumerate(self.role_order):
            entity = self.truth[role]
            det: dict[str, Any] = {
                "raw_id": f"raw_{tick:03d}_{index}",
                "role": role,
                "position": list(entity["pos"]),
                "velocity": list(entity["vel"]),
                "agent_id": entity["agent_id"],
                "state": dict(entity["state"]),
                "features": {"shape": list(APPEARANCE[entity["appearance"]])},
            }
            detections.append(det)
        return {
            "frame_id": f"frame_{tick:04d}",
            "timestamp": timestamp,
            "detections": detections,
        }

    def advance_other_agents(self, world: WorldState) -> None:
        dt = float(world.time_step)
        for oid in sorted(world.objects):
            obj = world.objects[oid]
            if obj.class_name != "vehicle":
                continue
            if getattr(obj, "agent_id", None) == "agent_ego":
                continue
            if obj.space is None or obj.kinematics is None:
                continue
            pos = obj.space.get("position")
            vel = obj.kinematics.get("velocity", (0.0, 0.0))
            if pos is None:
                continue
            vx, vy = float(vel[0]), float(vel[1])
            obj.space["position"] = (
                float(pos[0]) + vx * dt,
                float(pos[1]) + vy * dt,
            )
            if (vx * vx + vy * vy) ** 0.5 > 1e-9:
                obj.domain_state["status"] = "moving"

    def apply_scenario_rules(self, world: WorldState, next_step: int) -> None:
        if self.green_tick is not None:
            state = "green" if next_step >= self.green_tick else "red"
            for oid in sorted(world.objects):
                obj = world.objects[oid]
                if obj.class_name == "signal":
                    obj.domain_state["state"] = state

        clear_tick = self.spec.blocker_clear_tick
        if clear_tick is not None and next_step >= clear_tick:
            roles = role_objects(world)
            blocker = roles.get("blocker")
            if (
                blocker is not None
                and blocker.space is not None
                and blocker.kinematics is not None
            ):
                blocker_y = float(blocker.space["position"][1])
                if blocker_y < BLOCKER_SHOULDER_Y:
                    blocker.kinematics["velocity"] = (0.0, BLOCKER_CLEAR_SPEED)
                    blocker.domain_state["status"] = "moving"
                else:
                    blocker.kinematics["velocity"] = (0.0, 0.0)
                    blocker.domain_state["status"] = "stopped"

    def sync_from_world(self, world: WorldState) -> None:
        roles = role_objects(world)
        for role in self.role_order:
            obj = roles.get(role)
            if obj is None or obj.space is None:
                raise RuntimeError(f"truth sync failed: missing role {role!r}")
            entity = self.truth[role]
            pos = obj.space["position"]
            vel = (obj.kinematics or {}).get("velocity", (0.0, 0.0))
            entity["pos"] = [float(pos[0]), float(pos[1])]
            entity["vel"] = [float(vel[0]), float(vel[1])]
            if obj.class_name == "signal" or role == "signal":
                state = dict(entity.get("state") or {})
                state["state"] = str(obj.domain_state.get("state", "red"))
                entity["state"] = state
            elif obj.class_name == "vehicle":
                entity["state"] = {
                    "status": str(obj.domain_state.get("status", "moving")),
                    "speed_limit": float(
                        obj.domain_state.get("speed_limit", SPEED_LIMIT)
                    ),
                }
            else:
                entity["state"] = copy.deepcopy(obj.domain_state)


def role_objects(world: WorldState) -> dict[str, Any]:
    roles: dict[str, Any] = {}
    for oid in sorted(world.objects):
        obj = world.objects[oid]
        metadata = getattr(obj, "metadata", None) or {}
        role = metadata.get("role")
        if role:
            roles[str(role)] = obj
    return roles


def ego_signal_state(roles: dict[str, Any]) -> str:
    """Return the state of the signal that controls the ego's approach.

    Baseline uses a single ``signal`` role. The intersection scenario adds a
    cross-traffic signal with ``controls="cross"``; that signal is visible but
    must not apply the ego red-light constraint.
    """
    for obj in roles.values():
        if obj.class_name != "signal":
            continue
        controls = str(obj.domain_state.get("controls", "ego"))
        if controls == "cross":
            continue
        return str(obj.domain_state.get("state", "red"))
    return ""


@dataclass
class CorridorStepRecord:
    tick: int
    frame_id: str
    frame_timestamp: float
    world_step_before: int
    world_time_before: float
    raw_ids: list[str]
    classification: list[dict[str, Any]]
    tracked_ids: dict[str, str]
    objects_before: dict[str, Any]
    trace: dict[str, Any]
    selected_record: dict[str, Any] | None
    selected_action: dict[str, Any] | None
    selected_schema: str | None
    ego_before: tuple[float, float]
    ego_after: tuple[float, float]
    ego_speed_after: float
    roles_before: dict[str, tuple[float, float]]
    roles_after: dict[str, tuple[float, float]]
    lead_before: tuple[float, float] | None
    lead_after: tuple[float, float] | None
    light_before: str
    light_after: str
    world_step_after: int
    world_time_after: float
    destination_reached: bool


class CorridorScenario:
    """Steppable corridor scenario shared by demo, visualiser, and tests."""

    def __init__(
        self,
        scenario: str = "baseline",
        max_ticks: int | None = None,
        green_tick: int | None = None,
        budget_ms: float = 50.0,
        horizon: int = 2,
        max_projections: int = 200,
        ticks: int | None = None,
    ) -> None:
        if scenario not in SCENARIO_NAMES:
            raise ValueError(
                f"unknown corridor scenario {scenario!r}; choose from "
                f"{SCENARIO_NAMES}"
            )
        if ticks is not None and max_ticks is None:
            max_ticks = ticks
        self.name = scenario
        self.spec = make_scenario_spec(scenario)
        self.max_ticks = (
            int(max_ticks) if max_ticks is not None else int(self.spec.max_ticks)
        )
        self.green_tick = (
            green_tick if green_tick is not None else self.spec.green_tick
        )
        self.budget_ms = budget_ms
        self.horizon = horizon
        self.max_projections = max_projections
        self.reset()

    def reset(self) -> None:
        self.memory = MemorySystem()
        self.book = make_book()
        self.tracker = Tracker(
            max_missed_frames=2, position_gate=TRACK_POSITION_GATE
        )
        self.registry = ReaderRegistry(memory=self.memory, domain="corridor")
        self.registry.register(CorridorReader())
        self.engine = ThoughtEngine(
            PROFILE,
            self.memory,
            EngineConfig(
                horizon=self.horizon,
                max_projections=self.max_projections,
                budget_ms=self.budget_ms,
            ),
        )
        self.simulator = CorridorSimulator(self.spec, green_tick=self.green_tick)
        self.world: WorldState | None = None
        self.tick_index = 0
        self.records: list[CorridorStepRecord] = []
        self.tracked_ids_by_role: dict[str, list[str]] = {
            role: [] for role in self.spec.entities
        }
        self.finished_reason: str | None = None

    @property
    def finished(self) -> bool:
        return self.finished_reason is not None

    def _initial_context(self, ego_id: str) -> dict[str, Any]:
        context: dict[str, Any] = {
            "ego_id": ego_id,
            "agent_id": "agent_ego",
            "destination": [
                float(self.spec.destination[0]),
                float(self.spec.destination[1]),
            ],
            "initial_goal_distance": float(self.spec.destination[0]),
            "cruise_speed": CRUISE_SPEED,
        }
        if self.spec.lane_ys:
            context["lane_ys"] = [float(y) for y in self.spec.lane_ys]
        if self.spec.intersection_x is not None:
            context["intersection_x"] = float(self.spec.intersection_x)
        return context

    def step(self) -> CorridorStepRecord | None:
        if self.finished:
            return None
        tick = self.tick_index
        frame_ts = round(tick * TIME_STEP, 6)
        raw_frame = self.simulator.render(tick, frame_ts)
        perception = self.registry.read(
            "corridor",
            raw_frame,
            context={"domain": "corridor"},
            modality="structured",
        )
        raw_ids = [obj.id for obj in perception.objects]
        raw_by_identity = {id(obj): obj.id for obj in perception.objects}

        # Classify before tracking so the tracker stores labelled objects.
        match_results = classify_objects(
            self.book, perception.objects, self.memory, perception.frame_id
        )
        tracked = self.tracker.update(perception.objects, perception.timestamp)

        tracked_by_role: dict[str, Any] = {}
        for obj in tracked:
            metadata = getattr(obj, "metadata", None) or {}
            role = metadata.get("role")
            if role:
                tracked_by_role[str(role)] = obj

        missing = [
            role for role in self.spec.entities if role not in tracked_by_role
        ]
        if missing:
            raise RuntimeError(
                f"tracking failed at tick {tick}: missing roles {missing}; "
                f"roles={sorted(tracked_by_role)}"
            )

        classification: list[dict[str, Any]] = []
        for obj in tracked:
            result = match_results[id(obj)]
            classification.append(
                {
                    "raw_id": raw_by_identity[id(obj)],
                    "object_id": obj.id,
                    "status": result.status,
                    "class_name": obj.class_name,
                    "state": obj.state,
                    "confidence": round(float(obj.recognition_confidence), 6),
                }
            )

        for role, obj in tracked_by_role.items():
            self.tracked_ids_by_role[role].append(obj.id)

        # Record every unknown using its stable tracked id, not the raw
        # per-frame detection id, so the UnknownBucket sees one object.
        for obj in tracked:
            if obj.state == "UNKNOWN":
                self.memory.add_to_bucket(
                    {
                        "id": obj.id,
                        "signature": obj.signature,
                        "domain_state": obj.domain_state,
                        "timestamp": perception.timestamp,
                    }
                )

        objects = {obj.id: obj for obj in tracked}
        ego_obj = tracked_by_role["ego"]
        if self.world is None:
            self.world = WorldState(
                world_id="corridor_world_0",
                parent_world_id=None,
                step=tick,
                time_step=TIME_STEP,
                timestamp=frame_ts,
                domain="corridor",
                time_model="continuous",
                mode="normal",
                objects=objects,
                agents={},
                context=self._initial_context(ego_obj.id),
                goals=[make_goal()],
                constraints=list(CONSTRAINTS),
                attachments={},
            )
        else:
            self.world.objects = objects
            self.world.step = tick
            self.world.timestamp = frame_ts
            self.world.context["ego_id"] = ego_obj.id
            self.world.context["agent_id"] = "agent_ego"

        before_roles = role_objects(self.world)
        objects_before = copy.deepcopy(objects)
        world_step_before = int(self.world.step)
        world_time_before = round(float(self.world.timestamp), 6)
        ego_before = tuple(before_roles["ego"].space["position"])
        roles_before = {
            role: (float(obj.space["position"][0]), float(obj.space["position"][1]))
            for role, obj in before_roles.items()
            if obj.space is not None
        }
        lead_before = roles_before.get("lead")
        light_before = ego_signal_state(before_roles)

        trace = self.engine.decide(
            self.world, PROFILE, trace_id=f"corridor_tick_{tick:03d}"
        )
        selected_id = trace.get("selected")
        selected_record = None
        if selected_id is not None:
            selected_record = next(
                (
                    candidate
                    for candidate in trace.get("candidates", [])
                    if candidate.get("action_id") == selected_id
                ),
                None,
            )
        selected_action = (
            candidate_action(selected_record) if selected_record else None
        )

        # Apply the selected action to the real world, advance the other
        # agents and world time, then render the next simulator frame.
        if selected_action is not None:
            PROFILE.apply_candidate(self.world, selected_action)
        self.simulator.advance_other_agents(self.world)
        self.world.step += 1
        self.world.timestamp = round(frame_ts + TIME_STEP, 6)
        self.simulator.apply_scenario_rules(
            self.world, int(self.world.step)
        )
        self.simulator.sync_from_world(self.world)

        after_roles = role_objects(self.world)
        ego_after = tuple(after_roles["ego"].space["position"])
        roles_after = {
            role: (float(obj.space["position"][0]), float(obj.space["position"][1]))
            for role, obj in after_roles.items()
            if obj.space is not None
        }
        lead_after = roles_after.get("lead")
        light_after = ego_signal_state(after_roles)
        ego_speed_after = float(
            (after_roles["ego"].kinematics or {}).get("velocity", (0.0, 0.0))[0]
        )
        selected_schema = (
            selected_record.get("schema") if selected_record else None
        )
        destination_reached = _ego_reached_destination(
            self.world, self.spec.destination
        )
        fail_safe = trace.get("fail_safe") or {}
        if fail_safe.get("invoked"):
            self.finished_reason = "fail_safe"
        elif destination_reached:
            self.finished_reason = "destination"
        elif tick + 1 >= self.max_ticks:
            self.finished_reason = "max_ticks"

        record = CorridorStepRecord(
            tick=tick,
            frame_id=perception.frame_id,
            frame_timestamp=round(perception.timestamp, 6),
            world_step_before=world_step_before,
            world_time_before=world_time_before,
            raw_ids=raw_ids,
            classification=classification,
            tracked_ids={role: obj.id for role, obj in tracked_by_role.items()},
            objects_before=objects_before,
            trace=trace,
            selected_record=selected_record,
            selected_action=selected_action,
            selected_schema=selected_schema,
            ego_before=ego_before,
            ego_after=ego_after,
            ego_speed_after=ego_speed_after,
            roles_before=roles_before,
            roles_after=roles_after,
            lead_before=lead_before,
            lead_after=lead_after,
            light_before=light_before,
            light_after=light_after,
            world_step_after=int(self.world.step),
            world_time_after=round(float(self.world.timestamp), 6),
            destination_reached=destination_reached,
        )
        self.records.append(record)
        self.tick_index += 1
        return record

    def run(self) -> list[CorridorStepRecord]:
        self.reset()
        while not self.finished:
            self.step()
        return list(self.records)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a deep corridor end-to-end ANYA pipeline scenario."
    )
    parser.add_argument(
        "--scenario",
        choices=SCENARIO_NAMES,
        default="baseline",
        help="scenario preset to run (default: baseline)",
    )
    parser.add_argument(
        "--max-ticks",
        type=int,
        default=None,
        help="safety cap on ticks (default: scenario preset)",
    )
    args = parser.parse_args()

    scenario = CorridorScenario(scenario=args.scenario, max_ticks=args.max_ticks)
    print(
        f"Running corridor scenario '{scenario.name}': "
        f"{scenario.spec.description}"
    )
    print(
        f"{'tick':>4} {'light':>5} {'wall':>6} {'ego_x':>7} {'ego_y':>5} "
        f"{'ego_v':>5} {'lead_x':>7} {'action':>13} {'cost':>8} "
        f"{'mode':>8} {'unk':>4} {'ms':>7}"
    )
    for record in scenario.run():
        trace = record.trace
        budget_ms = trace.get("budget", {}).get("elapsed_ms")
        lead_x = (
            f"{record.lead_before[0]:>7.2f}"
            if record.lead_before is not None
            else f"{'-':>7}"
        )
        print(
            f"{record.tick:>4} {(record.light_before or '-'):>5} "
            f"{record.world_time_before:>6.1f} "
            f"{record.ego_before[0]:>7.2f} {record.ego_before[1]:>5.2f} "
            f"{record.ego_speed_after:>5.1f} "
            f"{lead_x} "
            f"{str(record.selected_schema):>13} "
            f"{float(record.selected_record.get('cost', 0.0)) if record.selected_record else 0.0:>8.4f} "
            f"{str(trace.get('final_mode', trace.get('mode', ''))):>8} "
            f"{len(trace.get('unknown_objects', [])):>4} "
            f"{float(budget_ms or 0.0):>7.2f}"
        )

    records = scenario.records
    first_stop = next(
        (r.tick for r in records if r.selected_schema == "stop"), None
    )
    cluster_samples = sum(
        len(cluster.sample_ids) for cluster in scenario.memory.bucket.clusters
    )
    print()
    print(f"Summary ({scenario.name})")
    with_lead = "lead" in scenario.tracked_ids_by_role
    print(f"  scenario: {scenario.spec.description}")
    for role in scenario.tracked_ids_by_role:
        ids = scenario.tracked_ids_by_role[role]
        stable = sorted(set(ids))
        print(f"  {role:<13} tracked ids: {', '.join(stable)}")
    print(
        f"  frames: {len(records)}   episodes: {len(scenario.memory.episodes)}   "
        f"unknown-bucket clusters: {len(scenario.memory.bucket.clusters)} "
        f"(samples={cluster_samples})"
    )
    print(
        f"  first stop: tick {first_stop}   finish: {scenario.finished_reason}   "
        f"destination_reached: {any(r.destination_reached for r in records)}"
    )
    if scenario.world is not None and records:
        last = records[-1]
        print(
            f"  final ego=({last.ego_after[0]:.2f}, {last.ego_after[1]:.2f})m   "
            f"world.step={scenario.world.step}   "
            f"world.timestamp={scenario.world.timestamp:.1f}s"
        )
        if with_lead and last.lead_after is not None:
            print(f"  final lead=({last.lead_after[0]:.2f}, {last.lead_after[1]:.2f})m")
    print()
    print(
        "Visualise this scenario with: "
        "PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. "
        f"python3 demos/visualize_corridor.py --scenario {scenario.name}"
    )
    print("(or select it in the Scenario box; default is baseline)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

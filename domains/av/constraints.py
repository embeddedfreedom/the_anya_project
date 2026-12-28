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
"""AV constraints: collision avoidance, speed limit, traffic light (Section 7.4).

All constraints are evaluated on projected Thought Copies after a candidate
move has been applied.  Cost is lower-is-better.
"""

from typing import Any

from core.constraint import Constraint
from core.copy import WorldState

from domains.av.actions import distance_between, speed_magnitude

CONSTRAINTS = [
    Constraint(
        id="collision_avoidance",
        category="safety",
        weight=1.0,
        hard=True,
        source="domain",
        description="vehicle must not collide with any object",
    ),
    Constraint(
        id="speed_limit",
        category="safety",
        weight=0.5,
        hard=True,
        source="domain",
        description="vehicle must not exceed speed limit",
    ),
    Constraint(
        id="traffic_light",
        category="safety",
        weight=1.0,
        hard=True,
        source="domain",
        description="vehicle must stop at red light",
    ),
    Constraint(
        id="comfort",
        category="comfort",
        weight=0.3,
        hard=False,
        source="domain",
        description="minimize jerk and lateral acceleration",
    ),
]

# Safety margin in meters for collision detection.
COLLISION_MARGIN = 2.0


def evaluate_candidate(
    projected: WorldState,
    candidate: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    """Check a post-move projected state against AV constraints.

    Spatial checks use projected positions: the ego after its candidate
    action and other moving vehicles after their predicted step.  Stopping
    near a red light is allowed; proceeding through its stop zone is not.
    """
    hard: list[str] = []
    soft: list[str] = []

    # --- Identify ego vehicle ---
    ctx = projected.context or {}
    ego_id = ctx.get("ego_id", "ego")
    ego = projected.objects.get(ego_id)
    if ego is None:
        hard.append("safety: ego vehicle not found")
        return {"feasible": False, "hard_violations": hard,
                "soft_violations": soft, "total_violation": 1.0,
                "cost": 1.0}

    ego_pos = ego.space.get("position") if ego.space else None
    if ego_pos is None:
        hard.append("safety: ego position unknown")
        return {"feasible": False, "hard_violations": hard,
                "soft_violations": soft, "total_violation": 1.0,
                "cost": 1.0}
    ego_xy = (float(ego_pos[0]), float(ego_pos[1]))

    ego_speed = 0.0
    if ego.kinematics:
        ego_speed = speed_magnitude(
            ego.kinematics.get("velocity", (0.0, 0.0))
        )

    # --- Active deduced impact / yield consequences on the Thought Copy ---
    ego_status = ego.domain_state.get("status")
    if ego_status == "impact_stopped":
        impacted = (ego.relations or {}).get("impacted") or []
        target = f" with {', '.join(str(x) for x in impacted)}" if impacted else ""
        hard.append(f"safety: deduced collision{target}")
    elif ego_status == "deduced_stop":
        yields = (ego.relations or {}).get("must_yield_to") or []
        target = f" for {', '.join(str(x) for x in yields)}" if yields else ""
        soft.append(f"deduction: STOPS_AT active{target}")

    # --- Speed limit check ---
    speed_limit = float(ego.domain_state.get("speed_limit", 30.0) or 30.0)
    if ego_speed > speed_limit:
        hard.append(
            f"safety: speed {ego_speed:.1f} exceeds limit {speed_limit:.1f}"
        )

    # --- Collision avoidance: ego vs other objects (projected positions) ---
    for oid in sorted(projected.objects):
        if oid == ego_id:
            continue
        obj = projected.objects[oid]
        pos = obj.space.get("position") if obj.space else None
        if pos is None:
            continue
        obj_xy = (float(pos[0]), float(pos[1]))
        dist = distance_between(ego_xy, obj_xy)
        if dist < COLLISION_MARGIN:
            hard.append(
                f"safety: collision with {oid} at distance {dist:.2f}m "
                f"(margin {COLLISION_MARGIN}m)"
            )

    # --- Traffic light: proceeding through a red light zone is forbidden.
    # A stopped or in-place candidate inside the zone remains feasible.
    action = str(candidate.get("action", ""))
    TRAFFIC_LIGHT_RADIUS = 5.0
    for oid in sorted(projected.objects):
        obj = projected.objects[oid]
        if obj.class_name != "traffic_light":
            continue
        light_pos = obj.space.get("position") if obj.space else None
        if light_pos is None:
            continue
        light_xy = (float(light_pos[0]), float(light_pos[1]))
        dist = distance_between(ego_xy, light_xy)
        if dist >= TRAFFIC_LIGHT_RADIUS:
            continue
        light_state = obj.domain_state.get("state", "red")
        if light_state == "red" and action == "move" and ego_speed > 1e-9:
            hard.append(
                f"safety: red traffic light {oid} at distance {dist:.2f}m "
                f"(must stop)"
            )
        elif light_state == "yellow" and action == "move" and ego_speed > 1e-9:
            soft.append(
                f"comfort: yellow traffic light {oid} at distance {dist:.2f}m"
            )

    # --- Goal progress: distance from projected ego position to destination ---
    progress_ratio = 0.0
    destination = ctx.get("destination")
    if isinstance(destination, (list, tuple)) and len(destination) >= 2:
        dest_xy = (float(destination[0]), float(destination[1]))
        remaining = distance_between(ego_xy, dest_xy)
        initial = float(ctx.get("initial_goal_distance", 20.0) or 20.0)
        progress_ratio = max(0.0, min(1.0, remaining / max(initial, 1.0)))
        soft.append(f"navigation: goal distance {remaining:.2f}m")

    # --- Comfort: kinetic-energy proxy based on projected speed ---
    comfort_ratio = 0.0
    if speed_limit > 0.0:
        comfort_ratio = max(0.0, min(1.0, (ego_speed / speed_limit) ** 2))
    if comfort_ratio > 0.25:
        soft.append(f"comfort: high speed {ego_speed:.1f}m/s")

    progress_cost = 0.75 * progress_ratio
    comfort_cost = 0.25 * comfort_ratio
    cost = round(min(1.0, progress_cost + comfort_cost), 6)

    feasible = len(hard) == 0
    return {
        "feasible": feasible,
        "hard_violations": hard,
        "soft_violations": soft,
        "soft_score": cost,
        "total_violation": 0.0 if feasible else 1.0,
        "cost": cost,
        "cost_breakdown": {
            "goal_distance": round(progress_cost, 6),
            "comfort": round(comfort_cost, 6),
        },
    }

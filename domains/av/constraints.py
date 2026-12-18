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
    """Check a post-move projected state against AV constraints."""
    hard: list[str] = []
    soft: list[str] = []
    soft_score = 0.0

    # --- Identify ego vehicle ---
    ego_id = projected.context.get("ego_id", "ego")
    ego = projected.objects.get(ego_id)
    if ego is None:
        hard.append("safety: ego vehicle not found")
        return {"feasible": False, "hard_violations": hard,
                "soft_violations": soft, "soft_score": soft_score}

    ego_pos = ego.space.get("position") if ego.space else None
    if ego_pos is None:
        hard.append("safety: ego position unknown")
        return {"feasible": False, "hard_violations": hard,
                "soft_violations": soft, "soft_score": soft_score}

    # --- Speed limit check ---
    speed_limit = ego.domain_state.get("speed_limit", 30.0)
    if ego.kinematics:
        speed = speed_magnitude(ego.kinematics.get("velocity", (0.0, 0.0)))
        if speed > speed_limit:
            hard.append(
                f"safety: speed {speed:.1f} exceeds limit {speed_limit:.1f}"
            )

    # --- Collision avoidance: ego vs other objects ---
    for oid, obj in projected.objects.items():
        if oid == ego_id:
            continue
        pos = obj.space.get("position") if obj.space else None
        if pos is None:
            continue
        dist = distance_between(ego_pos, pos)
        if dist < COLLISION_MARGIN:
            hard.append(
                f"safety: collision with {oid} at distance {dist:.2f}m "
                f"(margin {COLLISION_MARGIN}m)"
            )

    # --- Traffic light: must stop at red ---
    # A traffic light applies if the ego is within 5m of it.
    TRAFFIC_LIGHT_RADIUS = 5.0
    for oid, obj in projected.objects.items():
        if obj.class_name != "traffic_light":
            continue
        light_pos = obj.space.get("position") if obj.space else None
        if light_pos is None:
            continue
        dist = distance_between(ego_pos, light_pos)
        if dist < TRAFFIC_LIGHT_RADIUS:
            light_state = obj.domain_state.get("state", "red")
            if light_state == "red":
                hard.append(
                    f"safety: red traffic light {oid} at distance {dist:.2f}m"
                )
            elif light_state == "yellow":
                soft.append(
                    f"comfort: yellow traffic light {oid} at distance {dist:.2f}m"
                )
                soft_score += 0.2

    # --- Comfort: penalize high acceleration / lateral movement ---
    if ego.kinematics:
        speed = speed_magnitude(ego.kinematics.get("velocity", (0.0, 0.0)))
        # Comfort penalty scales with speed squared (kinetic energy proxy).
        comfort_penalty = min(1.0, (speed / speed_limit) ** 2) * 0.3
        if comfort_penalty > 0.05:
            soft.append(f"comfort: high speed {speed:.1f}m/s")
            soft_score += comfort_penalty

    feasible = len(hard) == 0
    return {
        "feasible": feasible,
        "hard_violations": hard,
        "soft_violations": soft,
        "soft_score": min(1.0, soft_score),
        "total_violation": 0.0 if feasible else 1.0,
        "cost": round(min(1.0, soft_score), 6),
        "cost_breakdown": {"comfort": round(min(1.0, soft_score), 6)},
    }

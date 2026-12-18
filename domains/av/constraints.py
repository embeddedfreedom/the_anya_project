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
"""AV constraints: collision avoidance, speed limit, traffic light (Section 7.4)."""

from typing import Any

from core.constraint import Constraint
from core.copy import WorldState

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


def evaluate_candidate(
    projected: WorldState,
    candidate: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    hard: list[str] = []
    soft: list[str] = []
    soft_score = 0.0

    # Collision check: ego vehicle vs other objects.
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

    for oid, obj in projected.objects.items():
        if oid == ego_id:
            continue
        pos = obj.space.get("position") if obj.space else None
        if pos is None:
            continue
        # Simple circle collision check.
        dist = ((ego_pos[0] - pos[0]) ** 2 + (ego_pos[1] - pos[1]) ** 2) ** 0.5
        if dist < 2.0:  # 2 meter safety margin
            hard.append(
                f"safety: collision with {oid} at distance {dist:.2f}m"
            )

    # Speed limit check.
    if ego.kinematics:
        speed = (ego.kinematics.get("velocity", (0.0, 0.0))[0] ** 2 +
                 ego.kinematics.get("velocity", (0.0, 0.0))[1] ** 2) ** 0.5
        if speed > 30.0:
            hard.append(f"safety: speed {speed:.1f} exceeds limit 30.0")

    return {
        "feasible": len(hard) == 0,
        "hard_violations": hard,
        "soft_violations": soft,
        "soft_score": soft_score,
    }

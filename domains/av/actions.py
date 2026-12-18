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
"""AV action schemas: move, rotate, stop, mode_switch (Section 10.3).

Move generation enumerates candidate continuations for the ego vehicle:
continue at current speed, stop, rotate left/right, or switch to a
cautious/emergency mode. Deeper legality (collision, speed limit,
traffic light) is evaluated during projection on the Thought Copy.
"""

from typing import Any

from core.copy import WorldState

SUPPORTED_ACTIONS = ["move", "rotate", "stop", "mode_switch"]

# Rotation angles in radians.
ROTATE_LEFT = -0.5   # ~28 degrees left
ROTATE_RIGHT = 0.5   # ~28 degrees right


def generate_candidates(world: WorldState, agent_id: str) -> list[dict[str, Any]]:
    """Generate AV candidates: continue, stop, rotate, mode switch."""
    candidates: list[dict[str, Any]] = []

    ego_id = world.context.get("ego_id", "ego")
    ego = world.objects.get(ego_id)
    if ego is None or ego.class_name != "vehicle":
        return candidates

    # Continue at current speed.
    candidates.append({
        "action_id": f"continue({ego_id})",
        "action": "move",
        "vehicle_id": ego_id,
        "agent_id": agent_id,
    })

    # Stop.
    candidates.append({
        "action_id": f"stop({ego_id})",
        "action": "stop",
        "vehicle_id": ego_id,
        "agent_id": agent_id,
    })

    # Rotate left.
    candidates.append({
        "action_id": f"rotate_left({ego_id})",
        "action": "rotate",
        "vehicle_id": ego_id,
        "agent_id": agent_id,
        "angle": ROTATE_LEFT,
    })

    # Rotate right.
    candidates.append({
        "action_id": f"rotate_right({ego_id})",
        "action": "rotate",
        "vehicle_id": ego_id,
        "agent_id": agent_id,
        "angle": ROTATE_RIGHT,
    })

    # Mode switch to cautious.
    candidates.append({
        "action_id": f"mode_switch({ego_id}->cautious)",
        "action": "mode_switch",
        "vehicle_id": ego_id,
        "agent_id": agent_id,
        "target_mode": "cautious",
    })

    candidates.sort(key=lambda c: c["action_id"])
    return candidates


def apply_candidate(world: WorldState, candidate: dict[str, Any]) -> None:
    """Apply an AV action to the Thought Copy (mutates copy only)."""
    action = candidate["action"]
    vid = candidate.get("vehicle_id", candidate.get("agent_id", "ego"))

    obj = world.objects.get(vid)
    if obj is None:
        return

    if action == "stop":
        k = obj.kinematics or {}
        k["velocity"] = (0.0, 0.0)
        obj.kinematics = k
        obj.domain_state["status"] = "stopped"
    elif action == "rotate":
        angle = candidate.get("angle", 0.0)
        # Rotate the velocity vector by the given angle.
        import math
        vx, vy = obj.kinematics.get("velocity", (0.0, 0.0)) if obj.kinematics else (0.0, 0.0)
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        new_vx = vx * cos_a - vy * sin_a
        new_vy = vx * sin_a + vy * cos_a
        k = obj.kinematics or {}
        k["velocity"] = (new_vx, new_vy)
        obj.kinematics = k
    elif action == "move":
        # Move forward by one timestep (domain-specific extrapolation).
        if obj.kinematics:
            vx, vy = obj.kinematics.get("velocity", (0.0, 0.0))
            dt = world.time_step
            pos = list(obj.space.get("position", [0.0, 0.0])) if obj.space else [0.0, 0.0]
            pos[0] += vx * dt
            pos[1] += vy * dt
            if obj.space is not None:
                obj.space["position"] = tuple(pos)
            obj.domain_state["status"] = "moving"
    elif action == "mode_switch":
        world.context["mode"] = candidate.get("target_mode", "normal")


def occupied_positions(world: WorldState) -> dict[str, tuple[float, float]]:
    """Return object id → position for all objects with a known position."""
    positions: dict[str, tuple[float, float]] = {}
    for oid, obj in world.objects.items():
        pos = obj.space.get("position") if obj.space else None
        if pos is not None:
            positions[oid] = pos
    return positions


def distance_between(pos_a: tuple[float, float], pos_b: tuple[float, float]) -> float:
    """Euclidean distance between two positions."""
    return ((pos_a[0] - pos_b[0]) ** 2 + (pos_a[1] - pos_b[1]) ** 2) ** 0.5


def speed_magnitude(velocity: tuple[float, float]) -> float:
    """Magnitude of a 2D velocity vector."""
    return (velocity[0] ** 2 + velocity[1] ** 2) ** 0.5

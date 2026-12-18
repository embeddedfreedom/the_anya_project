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
"""AV action schemas: move, rotate, stop, mode_switch (Section 10.3)."""

from typing import Any

from core.copy import WorldState

SUPPORTED_ACTIONS = ["move", "rotate", "stop", "mode_switch"]


def generate_candidates(world: WorldState, agent_id: str) -> list[dict[str, Any]]:
    """Generate AV candidates: continue, stop, lane change, mode switch."""
    candidates: list[dict[str, Any]] = []

    ego_id = world.context.get("ego_id", "ego")
    for obj in world.objects.values():
        if obj.id != ego_id and obj.class_name != "vehicle":
            continue
        if obj.id == ego_id:
            target = obj
        else:
            continue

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

        # Mode switch to cautious.
        candidates.append({
            "action_id": f"mode_switch({ego_id}->cautious)",
            "action": "mode_switch",
            "vehicle_id": ego_id,
            "target_mode": "cautious",
            "agent_id": agent_id,
        })

    candidates.sort(key=lambda c: c["action_id"])
    return candidates


def apply_candidate(world: WorldState, candidate: dict[str, Any]) -> None:
    """Apply an AV action to the Thought Copy (mutates copy only)."""
    action = candidate["action"]
    vid = candidate.get("vehicle_id", candidate.get("agent_id", "ego"))

    if action == "stop":
        obj = world.objects.get(vid)
        if obj is not None:
            k = obj.kinematics or {}
            k["velocity"] = (0.0, 0.0)
            obj.kinematics = k
            obj.domain_state["status"] = "stopped"
    elif action == "mode_switch":
        world.context["mode"] = candidate.get("target_mode", "normal")
    elif action == "move":
        # Move forward by one timestep (domain-specific extrapolation).
        obj = world.objects.get(vid)
        if obj is not None and obj.kinematics:
            vx, vy = obj.kinematics.get("velocity", (0.0, 0.0))
            dt = world.time_step
            pos = list(obj.space.get("position", [0.0, 0.0])) if obj.space else [0.0, 0.0]
            pos[0] += vx * dt
            pos[1] += vy * dt
            if obj.space is not None:
                obj.space["position"] = tuple(pos)

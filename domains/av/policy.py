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
"""AV agent policy features (Section 8.5).

Domain-defined features the AgentModel keys on: relative lane, relative
speed, relative distance, ego last action. No learning — hand-crafted
classical features.
"""

from typing import Any

from core.copy import WorldState

QUANTIZATION_BINS = 8


def quantize_feature(value: float, min_val: float, max_val: float) -> int:
    """Quantize a continuous feature to a discrete bin."""
    if max_val <= min_val:
        return 0
    normalized = (value - min_val) / (max_val - min_val)
    return max(0, min(QUANTIZATION_BINS - 1, int(normalized * QUANTIZATION_BINS)))


def relative_distance(
    world: WorldState, ego_id: str, other_id: str
) -> float | None:
    """Euclidean distance between ego and another object."""
    from domains.av.actions import distance_between

    ego = world.objects.get(ego_id)
    other = world.objects.get(other_id)
    if ego is None or other is None:
        return None
    ego_pos = ego.space.get("position") if ego.space else None
    other_pos = other.space.get("position") if other.space else None
    if ego_pos is None or other_pos is None:
        return None
    return distance_between(ego_pos, other_pos)


def relative_speed(
    world: WorldState, ego_id: str, other_id: str
) -> float | None:
    """Relative speed magnitude between ego and another object."""
    ego = world.objects.get(ego_id)
    other = world.objects.get(other_id)
    if ego is None or other is None:
        return None
    ego_vel = ego.kinematics.get("velocity", (0.0, 0.0)) if ego.kinematics else (0.0, 0.0)
    other_vel = other.kinematics.get("velocity", (0.0, 0.0)) if other.kinematics else (0.0, 0.0)
    from domains.av.actions import speed_magnitude
    return abs(speed_magnitude(ego_vel) - speed_magnitude(other_vel))


def predict_agent_move(world: WorldState, agent_id: str) -> dict[str, Any] | None:
    """Deterministic next action for another agent during projection.

    Simple heuristic: if the agent is a vehicle moving toward the ego
    within the collision margin, prefer stop; otherwise continue.
    """
    from domains.av.actions import distance_between

    ego_id = world.context.get("ego_id", "ego")
    ego = world.objects.get(ego_id)
    agent = world.objects.get(agent_id)
    if ego is None or agent is None:
        return None
    if agent.class_name != "vehicle":
        return None

    ego_pos = ego.space.get("position") if ego.space else None
    agent_pos = agent.space.get("position") if agent.space else None
    if ego_pos is None or agent_pos is None:
        return None

    dist = distance_between(ego_pos, agent_pos)
    if dist < 5.0:
        # Agent is close — prefer stopping to avoid collision.
        return {
            "action_id": f"stop({agent_id})",
            "action": "stop",
            "vehicle_id": agent_id,
            "agent_id": agent_id,
        }
    return None

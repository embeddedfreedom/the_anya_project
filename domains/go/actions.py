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
"""Go action schemas: ``move`` (place stone on intersection)."""

from typing import Any

from core.copy import WorldState

SUPPORTED_ACTIONS = ["move"]


def generate_candidates(world: WorldState, agent_id: str) -> list[dict[str, Any]]:
    """Generate candidate moves: place stone on any empty intersection."""
    side = world.context.get("side_to_move", "black")
    occupied = set()
    for obj in world.objects.values():
        state = obj.domain_state
        if state.get("color") is not None and state.get("point"):
            occupied.add(state["point"])

    candidates: list[dict[str, Any]] = []
    for point in sorted(world.context.get("intersections", [])):
        if point not in occupied:
            candidates.append({
                "action_id": f"place({side} at {point})",
                "action": "move",
                "stone_id": f"{side}_{point}",
                "color": side,
                "point": point,
                "agent_id": agent_id,
            })

    # Pass is always an option.
    candidates.append({
        "action_id": f"pass({side})",
        "action": "pass",
        "color": side,
        "agent_id": agent_id,
    })

    candidates.sort(key=lambda c: c["action_id"])
    return candidates


def apply_candidate(world: WorldState, candidate: dict[str, Any]) -> None:
    """Apply a move or pass to the Go board (Thought Copy only)."""
    if candidate["action"] == "pass":
        world.context["side_to_move"] = (
            "white" if world.context.get("side_to_move") == "black" else "black"
        )
        return
    stone_id = candidate["stone_id"]
    point = candidate["point"]
    color = candidate["color"]
    world.objects[stone_id] = __import__("domains.go.objects", fromlist=["make_stone_object"]).make_stone_object(  # type: ignore[attr-defined]
        stone_id, color, point
    )
    world.context["side_to_move"] = (
        "white" if world.context.get("side_to_move") == "black" else "black"
    )

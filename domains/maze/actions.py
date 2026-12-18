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
"""Maze action schemas: move up/down/left/right and stop (Section 10.3).

Move generation enumerates every legal direction from the agent's current
position.  A move into a wall or out of bounds is pruned as a static
precondition failure during candidate generation; the engine's constraint
evaluation layer confirms feasibility on the Thought Copy.

No pathfinding, no A*, no learned policy — the engine decides which move to
take by projecting each candidate forward and evaluating constraints.
"""

from __future__ import annotations

from typing import Any, List, Dict

from core.copy import WorldState, copy_world

from domains.maze.objects import (
    DIRECTIONS,
    SUPPORTED_ACTIONS,
    make_maze_objects,
    index_to_square,
    square_to_index,
    is_wall,
    is_exit,
)


def _agent_position(world: WorldState) -> tuple:
    """Find the agent's current (row, col) position."""
    for obj in world.objects.values():
        if obj.class_name == "agent" and obj.agent_id == "agent_0":
            ds = obj.domain_state
            return (ds["row"], ds["col"])
    raise ValueError("No agent_0 object found in world")


def _agent_object(world: WorldState):
    """Return the agent Object."""
    for obj in world.objects.values():
        if obj.class_name == "agent" and obj.agent_id == "agent_0":
            return obj
    raise ValueError("No agent_0 object found in world")


def generate_candidates(world: WorldState, agent_id: str) -> List[Dict[str, Any]]:
    """Generate candidate moves from the agent's current position.

    Returns one candidate per legal direction (up, down, left, right, stop).
    Moves into walls or out of bounds are not generated at all (static
    precondition pruning).
    """
    ar, ac = _agent_position(world)
    ctx = world.context or {}
    maze = ctx.get("maze")

    def _in_bounds(pos: tuple) -> bool:
        if maze is None:
            return True
        r, c = pos
        return 0 <= r < len(maze) and 0 <= c < len(maze[r])

    def _is_wall_pos(pos: tuple) -> bool:
        if is_wall_obj(world, pos):
            return True
        if maze is not None and _in_bounds(pos):
            r, c = pos
            return maze[r][c] == "#"
        return False

    candidates = []

    for direction, (dr, dc) in DIRECTIONS.items():
        nr, nc = ar + dr, ac + dc
        if not _in_bounds((nr, nc)):
            continue  # static precondition: cannot leave the maze
        if _is_wall_pos((nr, nc)):
            continue  # static precondition: cannot move into a wall

        candidates.append(
            {
                "action_id": f"move_{direction}",
                "action": f"move_{direction}",
                "agent_id": agent_id,
                "parameters": {
                    "from_square": index_to_square(ar, ac),
                    "to_square": index_to_square(nr, nc),
                    "from_row": ar,
                    "from_col": ac,
                    "to_row": nr,
                    "to_col": nc,
                    "direction": direction,
                },
            }
        )

    # Always include stop as an option
    candidates.append(
        {
            "action_id": "stop",
            "action": "stop",
            "agent_id": agent_id,
            "parameters": {
                "from_square": index_to_square(ar, ac),
                "to_square": index_to_square(ar, ac),
                "from_row": ar,
                "from_col": ac,
                "to_row": ar,
                "to_col": ac,
                "direction": "stop",
            },
        }
    )

    return candidates


def apply_candidate(world: WorldState, candidate: Dict[str, Any]) -> None:
    """Apply a move to the Thought Copy (mutates copy only).

    Updates the agent's position in domain_state, space, and the world
    context so that constraint evaluation on the projected copy sees the
    agent's new position (spatio-temporal projection, Section 8.4).
    """
    obj = _agent_object(world)
    to_row = candidate["parameters"]["to_row"]
    to_col = candidate["parameters"]["to_col"]

    obj.domain_state["row"] = to_row
    obj.domain_state["col"] = to_col
    obj.domain_state["position"] = [to_row, to_col]
    obj.space = {"position": [to_row, to_col]}
    obj.last_accessed = 0.0  # will be set by engine

    # Keep the context's agent_pos in sync with the projected position so
    # constraint evaluation (distance to exit, wall proximity, etc.) uses
    # the agent's location after the move, not the position before it.
    ctx = world.context or {}
    ctx["agent_pos"] = (to_row, to_col)


def occupied_positions(world: WorldState) -> List[tuple]:
    """Return all wall positions in the world."""
    positions = []
    for obj in world.objects.values():
        if obj.class_name == "wall":
            ds = obj.domain_state
            positions.append((ds["row"], ds["col"]))
    return positions


def is_wall_obj(world: WorldState, pos: tuple) -> bool:
    """Check if a position is occupied by a wall object."""
    r, c = pos
    for obj in world.objects.values():
        if obj.class_name == "wall":
            ds = obj.domain_state
            if ds["row"] == r and ds["col"] == c:
                return True
    return False


def is_exit_obj(world: WorldState, pos: tuple) -> bool:
    """Check if a position is the exit."""
    r, c = pos
    for obj in world.objects.values():
        if obj.class_name == "exit":
            ds = obj.domain_state
            if ds["row"] == r and ds["col"] == c:
                return True
    return False

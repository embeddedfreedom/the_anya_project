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
"""Maze constraints evaluated on projected Thought Copies (Section 14).

Hard constraints (any violation → candidate infeasible):
- ``c_wall_collision``: moving into a wall or out of bounds is infeasible.

Soft constraints (weighted violation → cost):
- ``c_distance_to_exit``: true shortest-path distance (BFS) to the exit.
  This is spaciotemporally aware: it knows the maze topology (walls block
  passage), so a candidate that steps into a dead-end corridor is penalised
  even if it is Manhattan-closer to the exit.
- ``c_step_cost``: every step has a small cost, encouraging shorter paths.

No wall-proximity penalty: in a maze the correct path often runs alongside
walls, so penalising wall adjacency misguides the agent.
"""

from __future__ import annotations

from collections import deque
from typing import Any

from core.constraint import Constraint

CONSTRAINTS = [
    Constraint(
        id="c_wall_collision",
        category="legality",
        weight=1.0,
        hard=True,
        source="domain",
        description="moving into a wall or out of bounds is infeasible",
    ),
    Constraint(
        id="c_distance_to_exit",
        category="navigation",
        weight=0.7,
        hard=False,
        source="domain",
        description="true shortest-path (BFS) distance to the exit increases cost",
    ),
    Constraint(
        id="c_step_cost",
        category="navigation",
        weight=0.3,
        hard=False,
        source="domain",
        description="every step has a small cost, encouraging shorter paths",
    ),
]

CONSTRAINT_BY_ID = {c.id: c for c in CONSTRAINTS}


def bfs_distance_to_exit(maze: list, start: tuple, goal: tuple) -> int | None:
    """True shortest-path distance through walkable cells (BFS).

    Returns None when the goal is not reachable from ``start`` (dead end).
    This is the spaciotemporal core of the maze domain: it captures the full
    topology of the maze, not just straight-line distance.
    """
    if start == goal:
        return 0
    rows = len(maze)
    if rows == 0:
        return None

    def _valid(pos: tuple) -> bool:
        r, c = pos
        return 0 <= r < rows and 0 <= c < len(maze[r])

    if start == goal:
        return 0
    if not _valid(start) or not _valid(goal):
        return None

    visited = {start}
    queue = deque([(start, 0)])
    while queue:
        (r, c), dist = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if not _valid((nr, nc)):
                continue
            if (nr, nc) in visited:
                continue
            if maze[nr][nc] == "#":
                continue
            if (nr, nc) == goal:
                return dist + 1
            visited.add((nr, nc))
            queue.append(((nr, nc), dist + 1))
    return None


def is_wall_obj_from_maze(maze: list, pos: tuple) -> bool:
    """Check if a position is a wall in the maze array."""
    r, c = pos
    if r < 0 or r >= len(maze) or c < 0 or c >= len(maze[r]):
        return True
    return maze[r][c] == "#"


def manhattan_distance(pos1: tuple, pos2: tuple) -> int:
    """Manhattan distance between two positions (kept for reference)."""
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])


def evaluate_candidate(
    projected: Any,
    candidate: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    """Check a projected board state against maze constraints.

    ``projected`` is a WorldState whose ``context`` holds:
      - ``maze``: 2D list of cell symbols
      - ``agent_pos``: (row, col) of the agent after the move
      - ``exit_pos``: (row, col) of the exit

    Returns a dict with ``feasible``, ``hard_violations``, ``soft_violations``,
    ``total_violation``, ``cost``, ``cost_breakdown``.
    """
    hard: list[str] = []
    soft: list[str] = []
    cost = 0.0

    ctx = projected.context or {}
    maze = ctx.get("maze")
    agent_pos = ctx.get("agent_pos")
    exit_pos = ctx.get("exit_pos")

    # --- Hard: wall collision ---
    if maze is not None and agent_pos is not None:
        if is_wall_obj_from_maze(maze, agent_pos):
            hard.append("legality: cannot move into a wall")

    # --- Soft: true shortest-path distance to exit (spaciotemporal) ---
    maze_cells = sum(len(row) for row in maze) if maze else 1
    max_dist = max(1, maze_cells)
    dist_cost = 0.0
    if maze is not None and agent_pos is not None and exit_pos is not None:
        bfs = bfs_distance_to_exit(maze, agent_pos, exit_pos)
        if bfs is None:
            # Dead end: can never reach the exit from here.
            dist_cost = 1.0
            soft.append("navigation: exit unreachable from this cell (dead end)")
        else:
            dist_cost = min(1.0, bfs / max_dist)
            soft.append(f"navigation: shortest-path distance to exit = {bfs}")
    else:
        dist_cost = 0.5
        soft.append("navigation: no exit position")
    cost += dist_cost * 0.7

    # --- Soft: step cost ---
    step_cost = 0.1
    cost += step_cost * 0.3
    soft.append("navigation: step cost")

    total_hard_violation = 1.0 if hard else 0.0
    total_soft_violation = min(1.0, (dist_cost + step_cost) / 2.0)
    raw = total_hard_violation + total_soft_violation
    total_violation = min(1.0, raw / 2.0)

    return {
        "feasible": len(hard) == 0,
        "hard_violations": hard,
        "soft_violations": soft,
        "total_violation": round(total_violation, 6),
        "cost": round(max(0.0, min(1.0, cost)), 6),
        "cost_breakdown": {
            "distance_to_exit": round(dist_cost * 0.7, 6),
            "step_cost": round(step_cost * 0.3, 6),
        },
    }

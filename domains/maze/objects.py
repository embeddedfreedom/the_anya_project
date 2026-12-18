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
"""Maze domain objects (Section 16).

Defines the object types used in the maze domain: agent, wall, empty cell,
and exit. Also defines the default maze layout.
"""

from typing import Any, List, Tuple

from core.object import Object

# Cell types
WALL = "#"
EMPTY = "."
AGENT = "A"
EXIT = "E"

# Direction vectors: (dr, dc) where dr is row change, dc is column change
DIRECTIONS = {
    "up": (-1, 0),   # row decreases -> moves up
    "down": (1, 0),  # row increases -> moves down
    "left": (0, -1), # col decreases -> moves left
    "right": (0, 1), # col increases -> moves right
}

# Action schemas supported
SUPPORTED_ACTIONS = ["move_up", "move_down", "move_left", "move_right", "stop"]

# Default maze layout (11x11). Walls (#), empty (.), agent (A), exit (E).
# The agent starts near the center; the exit is at the bottom-right.
DEFAULT_MAZE: List[List[str]] = [
    ["#", "#", "#", "#", "#", "#", "#", "#", "#", "#", "#"],
    ["#", ".", ".", ".", "#", ".", ".", ".", ".", ".", "#"],
    ["#", ".", "#", ".", "#", ".", "#", "#", "#", ".", "#"],
    ["#", ".", "#", ".", ".", ".", ".", ".", "#", ".", "#"],
    ["#", ".", "#", "#", "#", "#", "#", ".", "#", ".", "#"],
    ["#", ".", ".", ".", ".", "#", ".", ".", "#", ".", "#"],
    ["#", "#", "#", "#", ".", "#", "#", ".", "#", ".", "#"],
    ["#", ".", ".", ".", ".", ".", ".", ".", "#", ".", "#"],
    ["#", ".", "#", "#", "#", "#", "#", "#", "#", ".", "#"],
    ["#", ".", ".", ".", ".", ".", ".", ".", ".", "E", "#"],
    ["#", "#", "#", "#", "#", "#", "#", "#", "#", "#", "#"],
]

# Starting position of the agent (row, col).
# Drop anya in the middle of the maze; she must find her way out to the exit.
DEFAULT_START_POS = (5, 4)


def square_to_index(square: str) -> tuple:
    """Convert algebraic coordinate (e.g. "3,5") to (row, col) tuple."""
    parts = square.split(",")
    return int(parts[0]), int(parts[1])


def index_to_square(row: int, col: int) -> str:
    """Convert (row, col) tuple to algebraic coordinate string."""
    return f"{row},{col}"


def manhattan_distance(pos1: tuple, pos2: tuple) -> int:
    """Manhattan distance between two positions."""
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])


def find_object_positions(maze: List[List[str]], symbol: str) -> List[tuple]:
    """Find all positions of a given symbol in the maze."""
    positions = []
    for r in range(len(maze)):
        for c in range(len(maze[r])):
            if maze[r][c] == symbol:
                positions.append((r, c))
    return positions


def is_wall(maze: List[List[str]], pos: tuple) -> bool:
    """Check if a position is a wall."""
    r, c = pos
    if r < 0 or r >= len(maze) or c < 0 or c >= len(maze[r]):
        return True  # Out of bounds counts as wall
    return maze[r][c] == WALL


def is_exit(maze: List[List[str]], pos: tuple) -> bool:
    """Check if a position is the exit."""
    r, c = pos
    if r < 0 or r >= len(maze) or c < 0 or c >= len(maze[r]):
        return False
    return maze[r][c] == EXIT


def is_empty(maze: List[List[str]], pos: tuple) -> bool:
    """Check if a position is empty (not a wall)."""
    r, c = pos
    if r < 0 or r >= len(maze) or c < 0 or c >= len(maze[r]):
        return False
    return maze[r][c] in (EMPTY, AGENT, EXIT)


def occupied_positions(maze: List[List[str]]) -> List[tuple]:
    """Return all occupied (wall) positions."""
    return find_object_positions(maze, WALL)


def make_maze_objects(maze: List[List[str]], agent_pos: tuple) -> List[Any]:
    """Build Object records from a maze layout."""
    objects: List[Any] = []

    # Add wall objects
    for r in range(len(maze)):
        for c in range(len(maze[r])):
            if maze[r][c] == WALL:
                obj = Object(
                    id=f"wall_{r}_{c}",
                    class_name="wall",
                    class_type="object",
                    agent_id=None,
                    domain_state={
                        "symbol": "#",
                        "position": [r, c],
                        "row": r,
                        "col": c,
                        "is_wall": True,
                    },
                    signature={},
                    signature_valid={},
                    space={"position": [r, c]},
                    kinematics=None,
                    material=None,
                    relations={},
                    actions_allowed=[],
                    salience=0.0,
                    recognition_confidence=1.0,
                    state="KNOWN",
                    intentions=[],
                    memory_links=[],
                    constraints=[],
                    attachments=[],
                    metadata={},
                    last_accessed=0.0,
                )
                objects.append(obj)

    # Add the first exit object
    exit_added = False
    for r in range(len(maze)):
        for c in range(len(maze[r])):
            if maze[r][c] == EXIT and not exit_added:
                exit_added = True
                obj = Object(
                    id="exit_0",
                    class_name="exit",
                    class_type="context_fact",
                    agent_id=None,
                    domain_state={
                        "symbol": "E",
                        "position": [r, c],
                        "row": r,
                        "col": c,
                        "is_exit": True,
                    },
                    signature={},
                    signature_valid={},
                    space={"position": [r, c]},
                    kinematics=None,
                    material=None,
                    relations={},
                    actions_allowed=[],
                    salience=0.0,
                    recognition_confidence=1.0,
                    state="KNOWN",
                    intentions=[],
                    memory_links=[],
                    constraints=[],
                    attachments=[],
                    metadata={},
                    last_accessed=0.0,
                )
                objects.append(obj)

    # Add agent object
    ar, ac = agent_pos
    obj = Object(
        id="agent_0",
        class_name="agent",
        class_type="agent",
        agent_id="agent_0",
        domain_state={
            "symbol": "A",
            "position": [ar, ac],
            "row": ar,
            "col": ac,
            "is_agent": True,
        },
        signature={},
        signature_valid={},
        space={"position": [ar, ac]},
        kinematics=None,
        material=None,
        relations={},
        actions_allowed=["move_up", "move_down", "move_left", "move_right", "stop"],
        salience=1.0,
        recognition_confidence=1.0,
        state="KNOWN",
        intentions=[],
        memory_links=[],
        constraints=[],
        attachments=[],
        metadata={},
        last_accessed=0.0,
    )
    objects.append(obj)

    return objects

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
"""Maze reader plugin (Section 5.1).

Reads a maze layout (list of lists of strings) into Object records.
Each cell becomes an object: wall, agent, exit, or empty.
"""

from __future__ import annotations

from typing import Any

from core.object import Object
from core.reader import PerceptionPlugin, PerceptionResult

from domains.maze.actions import (
    generate_candidates,
    is_wall_obj,
    is_exit_obj,
)
from domains.maze.objects import DEFAULT_MAZE, DEFAULT_START_POS


class MazeReader(PerceptionPlugin):
    name = "maze_reader"
    version = "1.0"
    modalities = ["array", "text"]
    supported_domains = ["maze"]

    def read(self, raw_input: Any, context: dict[str, Any]) -> PerceptionResult:
        """Parse a maze array into Object records.

        ``raw_input`` can be:
        - A list of lists of strings (the maze grid)
        - None (uses DEFAULT_MAZE)
        - A string with newline-separated rows
        """
        errors: list = []
        degraded = False

        if raw_input is None:
            maze = DEFAULT_MAZE
        elif isinstance(raw_input, str):
            lines = raw_input.strip().splitlines()
            if lines:
                maze = [list(line) for line in lines]
            else:
                maze = DEFAULT_MAZE
                degraded = True
                errors.append("Empty maze string; using default maze")
        elif isinstance(raw_input, list) and raw_input and all(
            isinstance(row, (str, list, tuple)) for row in raw_input
        ):
            maze = [list(row) for row in raw_input]
        else:
            maze = DEFAULT_MAZE
            degraded = True
            errors.append(f"Unsupported input type: {type(raw_input)}; using default maze")

        # Find first agent position (ragged-row safe).
        agent_pos = DEFAULT_START_POS
        for r, row in enumerate(maze):
            for c, cell in enumerate(row):
                if cell == "A":
                    agent_pos = (r, c)
                    break
            else:
                continue
            break

        objects = []

        # Add wall objects
        for r in range(len(maze)):
            for c in range(len(maze[r])):
                if maze[r][c] == "#":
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

        # Add exit object (first exit only)
        exit_found = False
        for r in range(len(maze)):
            for c in range(len(maze[r])):
                if maze[r][c] == "E":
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
                    exit_found = True
                    break
            if exit_found:
                break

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

        return PerceptionResult(
            frame_id="maze_frame",
            timestamp=0.0,
            objects=objects,
            degraded=degraded,
            errors=errors,
        )


# For direct maze reading without the plugin wrapper
def read_maze(maze: list) -> list:
    """Convenience: read a maze array into Object records."""
    reader = MazeReader()
    return reader.read(maze, {}).objects

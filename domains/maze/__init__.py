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
"""Maze domain for ANYA (Section 18).

A grid-based maze domain where an agent must navigate from a start position
to an exit while avoiding walls. Demonstrates ANYA's spatiotemporal thinking
capability: the engine projects candidate moves forward on Thought Copies,
evaluates wall collisions and goal proximity, and selects the safest path.

No neural networks, no LLMs, no gradients. Pure deterministic constraint
evaluation over a grid world.
"""

from domains.maze.actions import (
    apply_candidate,
    generate_candidates,
    occupied_positions,
    is_wall_obj,
    is_exit_obj,
)
from domains.maze.config import PROFILE, MazeProfile, make_book, make_world
from domains.maze.constraints import CONSTRAINTS, evaluate_candidate
from domains.maze.fail_safe import freeze_at_position
from domains.maze.modes import MODES, fallback_modes
from domains.maze.objects import manhattan_distance
from domains.maze.reader import MazeReader, DEFAULT_MAZE

__all__ = [
    "PROFILE",
    "MazeProfile",
    "MazeReader",
    "make_book",
    "make_world",
    "apply_candidate",
    "generate_candidates",
    "evaluate_candidate",
    "freeze_at_position",
    "CONSTRAINTS",
    "MODES",
    "fallback_modes",
    "DEFAULT_MAZE",
    "occupied_positions",
    "is_wall_obj",
    "is_exit_obj",
    "manhattan_distance",
]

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

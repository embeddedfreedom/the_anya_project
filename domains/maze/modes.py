"""Maze modes and mode fallback graph (Section 18.3).

Maze is a single-mode domain: explore. If no move is possible, the
fail-safe (freeze_at_position) is invoked.
"""

from core.mode import Mode

MODES = {
    "explore": Mode(
        id="explore",
        domain="maze",
        active_object_classes=["agent", "wall", "exit"],
        action_schemas=["move_up", "move_down", "move_left", "move_right", "stop"],
        constraints=["c_wall_collision", "c_distance_to_exit", "c_step_cost"],
        fail_safe="freeze_at_position",
        allowed_transitions=[],
    ),
}


def fallback_modes(current_mode: str) -> list:
    """Modes to try, starting with the current mode."""
    if current_mode == "explore":
        return ["explore"]
    return [current_mode]

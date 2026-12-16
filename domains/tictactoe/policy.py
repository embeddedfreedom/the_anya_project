"""Tic-Tac-Toe agent policy features (Section 8.5).

Hand-crafted classical features: relative position, whether a move completes
a line, center ownership. No learning.
"""

from typing import Any

from core.copy import WorldState


def winning_move_available(world: WorldState, color: str) -> bool:
    """True if ``color`` has a move that completes a line immediately."""
    from domains.tictactoe.actions import empty_cells, apply_candidate, has_won
    from core.copy import copy_world

    for square in empty_cells(world):
        proj = copy_world(world)
        # Temporarily place the mark to test.
        proj.context["side_to_move"] = color  # so ownership check passes
        from domains.tictactoe.objects import make_mark_object
        mark_id = f"mark_{color}_{square}"
        proj.objects[mark_id] = make_mark_object(mark_id, color, square, True)
        cell_id = "cell_" + square
        if cell_id in proj.objects:
            proj.objects[cell_id].domain_state["occupied"] = True
            proj.objects[cell_id].domain_state["by"] = color
        if has_won(proj, color):
            return True
    return False


def center_is_free(world: WorldState) -> bool:
    """True if the center square (5) is unoccupied."""
    from domains.tictactoe.actions import occupied_by
    return occupied_by(world, "5") is None

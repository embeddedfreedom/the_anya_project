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

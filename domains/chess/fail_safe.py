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
"""Chess fail-safe hook: game_over (Section 19.5).

Returns the game result when no feasible candidate exists:
- checkmate: the opponent wins
- stalemate: draw
- insufficient material / fifty-move rule: draw
"""

from typing import Any

from core.copy import WorldState

from domains.chess.actions import (
    is_checkmate,
    is_fifty_move_draw,
    is_insufficient_material,
    is_stalemate,
    winner,
)


def game_over(world: WorldState) -> dict[str, Any]:
    """Evaluate the terminal position and return a fail-safe result."""
    ctx = world.context or {}
    board = ctx.get("board")
    side_to_move = ctx.get("side_to_move", "white")
    halfmove_clock = ctx.get("halfmove_clock", 0)

    result: dict[str, Any] = {
        "invoked": True,
        "hook": "game_over",
        "reason": "no feasible candidate",
    }

    if board is None:
        result["result"] = "no_board"
        result["message"] = "no board available; game cannot continue"
        return result

    if is_checkmate(board, side_to_move):
        winning = winner(board, side_to_move)
        result["result"] = "checkmate"
        result["winner"] = winning
        result["message"] = f"checkmate: {winning} wins"
        return result

    if is_stalemate(board, side_to_move):
        result["result"] = "stalemate"
        result["draw"] = True
        result["message"] = "stalemate: draw"
        return result

    if is_insufficient_material(board):
        result["result"] = "insufficient_material"
        result["draw"] = True
        result["message"] = "insufficient material: draw"
        return result

    if is_fifty_move_draw(halfmove_clock):
        result["result"] = "fifty_move_rule"
        result["draw"] = True
        result["message"] = "fifty-move rule: draw"
        return result

    result["result"] = "no_legal_move"
    result["message"] = "no legal move available; game over"
    return result

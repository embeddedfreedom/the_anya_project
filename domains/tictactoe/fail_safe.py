"""Tic-Tac-Toe fail-safe: game over, no illegal move (Section 19.5)."""

from typing import Any

from core.copy import WorldState


def game_over(world: WorldState) -> dict[str, Any]:
    """Called when no feasible move remains (board full or no legal placement).

    Reports the result (win/draw) and the side to move, never an illegal move.
    """
    side = world.context.get("side_to_move", "unknown")
    from domains.tictactoe.actions import has_won

    winner = None
    for color in ("X", "O"):
        if has_won(world, color):
            winner = color
            break

    if winner:
        result = "win"
        message = f"{winner} wins; no further moves."
    else:
        result = "draw"
        message = "board full with no winner; game is a draw."

    return {
        "invoked": True,
        "hook": "game_over",
        "result": result,
        "message": message,
        "side_to_move": side,
        "winner": winner,
    }

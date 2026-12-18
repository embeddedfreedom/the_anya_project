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
"""Tic-Tac-Toe action schemas: ``move`` (place a mark) (Section 10.3).

Move generation enumerates every empty cell as a candidate placement for the
side to move. Deeper legality (win detection, no overwriting) is evaluated
during projection on the Thought Copy.
"""

from typing import Any

from core.copy import WorldState
from domains.tictactoe.objects import POSITIONS

SUPPORTED_ACTIONS = ["move"]

# Winning lines on a 3x3 grid numbered 1..9 (row-major).
WIN_LINES: list[tuple[str, str, str]] = [
    ("1", "2", "3"),
    ("4", "5", "6"),
    ("7", "8", "9"),
    ("1", "4", "7"),
    ("2", "5", "8"),
    ("3", "6", "9"),
    ("1", "5", "9"),
    ("3", "5", "7"),
]


def square_index(square: str) -> int:
    return int(square) - 1


def occupied_by(world: WorldState, square: str) -> str | None:
    """Return the color occupying ``square``, or None if empty."""
    for obj in world.objects.values():
        state = obj.domain_state
        if state.get("square") == square and state.get("piece_type") == "mark":
            return state.get("color")
    return None


def mark_at(world: WorldState, square: str, color: str) -> bool:
    """True if ``color`` has a mark on ``square``."""
    return occupied_by(world, square) == color


def has_won(world: WorldState, color: str) -> bool:
    """True if ``color`` has 3 marks in a winning line."""
    for a, b, c in WIN_LINES:
        if mark_at(world, a, color) and mark_at(world, b, color) and mark_at(world, c, color):
            return True
    return False


def empty_cells(world: WorldState) -> list[str]:
    """Return squares with no mark on them."""
    occupied = {
        state.get("square")
        for obj in world.objects.values()
        if (state := obj.domain_state).get("piece_type") == "mark"
    }
    return [sq for sq in POSITIONS if sq not in occupied]


def would_win(world: WorldState, color: str, square: str) -> bool:
    """True if placing ``color`` on ``square`` would complete a winning line."""
    for line in WIN_LINES:
        if square in line and all(
            sq == square or mark_at(world, sq, color) for sq in line
        ):
            return True
    return False


def is_terminal(world: WorldState) -> bool:
    """True when the board is won or full."""
    return has_won(world, "X") or has_won(world, "O") or not empty_cells(world)


def make_candidate(side: str, square: str) -> dict[str, Any]:
    return {
        "action_id": f"move({side} -> {square})",
        "action": "move",
        "color": side,
        "square": square,
        "mark_id": f"mark_{side}_{square}",
        "agent_id": f"agent_{side}",
    }


def choose_agent_move(world: WorldState, side: str) -> dict[str, Any] | None:
    """Deterministic greedy policy for the side to move (Section 8.5 fallback).

    Priority: take an immediate win, block the opponent's immediate win,
    take center, take a corner, otherwise take the first empty square.
    """
    empty = empty_cells(world)
    if not empty:
        return None
    for square in empty:
        if would_win(world, side, square):
            return make_candidate(side, square)
    opponent = "O" if side == "X" else "X"
    for square in empty:
        if would_win(world, opponent, square):
            return make_candidate(side, square)
    if "5" in empty:
        return make_candidate(side, "5")
    for square in ("1", "3", "7", "9"):
        if square in empty:
            return make_candidate(side, square)
    return make_candidate(side, empty[0])


def generate_candidates(world: WorldState, agent_id: str) -> list[dict[str, Any]]:
    """Generate a candidate move for every empty cell for the side to move."""
    side = world.context.get("side_to_move", "X")
    candidates: list[dict[str, Any]] = []

    for square in empty_cells(world):
        cand = make_candidate(side, square)
        cand["agent_id"] = agent_id
        candidates.append(cand)

    candidates.sort(key=lambda c: c["action_id"])
    return candidates


def apply_candidate(world: WorldState, candidate: dict[str, Any]) -> None:
    """Apply a placement to a Thought Copy (mutates copy only).

    Places the mark on the target cell and switches side to move.
    """
    color = candidate["color"]
    square = candidate["square"]

    if occupied_by(world, square) is not None:
        raise ValueError(
            f"cell {square} is already occupied by {occupied_by(world, square)}"
        )

    # Add (or update) the mark object.
    mark_id = f"mark_{color}_{square}"
    if mark_id in world.objects:
        world.objects[mark_id].domain_state["square"] = square
        world.objects[mark_id].domain_state["has_moved"] = True
    else:
        from domains.tictactoe.objects import make_mark_object
        mark = make_mark_object(
            mark_id=mark_id,
            color=color,
            square=square,
            has_moved=True,
        )
        world.objects[mark.id] = mark

    # Update the cell context fact.
    cell_id = "cell_" + square
    if cell_id in world.objects:
        cell = world.objects[cell_id]
        cell.domain_state["occupied"] = True
        cell.domain_state["by"] = color

    # Switch side to move.
    world.context["side_to_move"] = "O" if world.context.get("side_to_move") == "X" else "X"

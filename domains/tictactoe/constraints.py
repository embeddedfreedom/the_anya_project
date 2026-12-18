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
"""Tic-Tac-Toe constraints evaluated on projected Thought Copies (Section 14).

`evaluate_candidate` is called by the engine AFTER the candidate move has
been applied to the Thought Copy (and after the projected opponent reply).
Cost is lower-is-better: winning now is best; surviving forks next; then
positional preference (center, corners, edges).
"""

from typing import Any

from core.constraint import Constraint
from core.copy import WorldState

from domains.tictactoe.actions import (
    empty_cells,
    has_won,
    occupied_by,
    would_win,
)

CONSTRAINTS = [
    Constraint(
        id="cell_empty",
        category="legality",
        weight=1.0,
        hard=True,
        source="domain",
        description="the target cell must be empty before placing a mark",
    ),
    Constraint(
        id="turn_ownership",
        category="legality",
        weight=1.0,
        hard=True,
        source="domain",
        description="only the side to move may place a mark",
    ),
    Constraint(
        id="win_progress",
        category="strategic",
        weight=0.4,
        hard=False,
        source="domain",
        description="a move that completes a line scores progress toward the win",
    ),
    Constraint(
        id="center_preference",
        category="strategic",
        weight=0.1,
        hard=False,
        source="domain",
        description="taking the center square is mildly preferred",
    ),
]


def evaluate_candidate(
    projected: WorldState,
    candidate: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    """Check a post-move projected state against tic-tac-toe constraints."""
    hard: list[str] = []
    soft: list[str] = []
    color = candidate.get("color")
    square = candidate.get("square")
    opponent = "O" if color == "X" else "X"

    # The candidate's own mark must be on the target square post-move.
    occ = occupied_by(projected, square) if square is not None else None
    if color is not None and occ != color:
        hard.append(
            f"legality: {color} mark not on {square} after move "
            f"(occupied by {occ})"
        )

    if has_won(projected, opponent):
        hard.append(f"legality: {opponent} completes a winning line")

    won = has_won(projected, color) if color else False
    if won:
        soft.append(f"strategic: {color} completes a winning line")

    if won:
        cost = 0.0
    else:
        threats = sum(
            1
            for sq in empty_cells(projected)
            if color is not None and would_win(projected, color, sq)
        )
        if threats > 0:
            cost = 0.05  # fork / surviving threat
        elif square == "5":
            cost = 0.1
        elif square in ("1", "3", "7", "9"):
            cost = 0.2
        else:
            cost = 0.3

    feasible = len(hard) == 0
    return {
        "feasible": feasible,
        "hard_violations": hard,
        "soft_violations": soft,
        "soft_score": 1.0 if won else 0.0,
        "total_violation": 0.0 if feasible else 1.0,
        "cost": cost,
        "cost_breakdown": {"positional": cost},
    }

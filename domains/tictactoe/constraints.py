"""Tic-Tac-Toe constraints evaluated on Thought Copies (Section 14).

Hard constraints: cell must be empty, turn ownership respected. Soft
constraints: win progress, center preference (hand-tuned, never learned).

The projected copy passed here is the state *before* the candidate's own
mark is placed (the engine's generic projection does not know how to apply
a tic-tac-toe move). Win detection therefore simulates the placement
internally. Cell-emptiness and turn ownership are checked on the current
state.
"""

from typing import Any

from core.constraint import Constraint
from core.copy import WorldState, copy_world

from domains.tictactoe.actions import occupied_by, has_won
from domains.tictactoe.objects import make_mark_object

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


def _would_win(projected: WorldState, color: str, square: str) -> bool:
    """Simulate placing ``color`` on ``square`` and check for a win."""
    proj_test = copy_world(projected)
    mark_id = f"mark_{color}_{square}"
    proj_test.objects[mark_id] = make_mark_object(mark_id, color, square, True)
    cell_id = "cell_" + square
    if cell_id in proj_test.objects:
        proj_test.objects[cell_id].domain_state["occupied"] = True
        proj_test.objects[cell_id].domain_state["by"] = color
    from domains.tictactoe.actions import has_won

    return has_won(proj_test, color)


def evaluate_candidate(
    projected: WorldState,
    candidate: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    """Check a candidate against constraints on the projected copy.

    The copy is the pre-move state. Cell emptiness and turn ownership are
    checked directly; win progress is simulated internally.
    """
    hard: list[str] = []
    soft: list[str] = []
    soft_score = 0.0

    color = candidate.get("color")
    square = candidate.get("square")

    # Turn ownership: only side_to_move may place.
    side_to_move = projected.context.get("side_to_move", "X")
    if color != side_to_move:
        hard.append(f"legality: {color} is not the side to move (expected {side_to_move})")

    # Cell empty on the current (pre-move) state.
    if square is not None and occupied_by(projected, square) is not None:
        hard.append(f"legality: cell {square} already occupied by {occupied_by(projected, square)}")

    # Win progress: simulate the placement and check for a completed line.
    if color is not None and square is not None and occupied_by(projected, square) is None:
        if _would_win(projected, color, square):
            soft.append(f"strategic: {color} completes a winning line")
            soft_score += 1.0

    # Opponent win: if the projected state (after this move + opponent's
    # predicted response) shows the opponent has won, this move is a loss.
    opponent = "O" if color == "X" else "X"
    if color is not None and has_won(projected, opponent):
        hard.append(f"legality: {opponent} wins after this move — candidate is a loss")

    # Ego win bonus: if this move leads to ego winning during projection,
    # prefer it (negative soft score = bonus).
    if color is not None and has_won(projected, color):
        soft.append(f"strategic: {color} wins during projection")
        soft_score -= 0.5

    # Center preference: taking square "5".
    if square == "5":
        soft.append("strategic: center square taken")
        soft_score += 0.1

    return {
        "feasible": len(hard) == 0,
        "hard_violations": hard,
        "soft_violations": soft,
        "soft_score": soft_score,
    }

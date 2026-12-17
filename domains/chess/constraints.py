"""Chess constraints evaluated on projected Thought Copies (Section 14).

Hard constraints (any violation → candidate infeasible):
- ``c_king_safety``: after the move (and the opponent's reply at deeper
  horizons), the own king must not be capturable.
- ``c_no_king_capture``: a move may not capture the opposing king directly
  (the game ends by checkmate before that).

Legality constraints (piece movement, no own-piece capture) are enforced by
``generate_candidates`` before projection, so they are not re-checked here.

Soft constraints (weighted violation → cost):
- ``check_given``: putting the opponent in check is good (negative cost).
- ``material_balance``: capturing material is good; losing material is bad.
- ``piece_safety``: moving a piece to a square it can be captured on next
  reply is risky.
"""

from __future__ import annotations

from typing import Any

from domains.chess.actions import (
    _opponent,
    is_checkmate,
    is_king_in_check,
    is_square_attacked,
    is_stalemate,
    is_terminal,
    piece_at,
)
from domains.chess.objects import PIECE_VALUES
from core.constraint import Constraint

CONSTRAINTS = [
    Constraint(
        id="c_king_safety",
        category="king_safety",
        weight=1.0,
        hard=True,
        source="domain",
        description="the own king must not be left in check after the move",
    ),
    Constraint(
        id="c_no_king_capture",
        category="legality",
        weight=1.0,
        hard=True,
        source="domain",
        description="may not capture the opposing king (game ends by checkmate)",
    ),
    Constraint(
        id="c_check_given",
        category="tempo",
        weight=0.4,
        hard=False,
        source="domain",
        description="putting the opponent in check reduces cost",
    ),
    Constraint(
        id="c_material",
        category="material",
        weight=0.3,
        hard=False,
        source="domain",
        description="capturing material reduces cost; losing material increases it",
    ),
    Constraint(
        id="c_piece_safety",
        category="safety",
        weight=0.3,
        hard=False,
        source="domain",
        description="moving to a square the opponent can capture next reply increases cost",
    ),
]

CONSTRAINT_BY_ID = {c.id: c for c in CONSTRAINTS}


def evaluate_candidate(
    projected: Any,
    candidate: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    """Check a projected board state against chess constraints.

    ``projected`` is a WorldState whose ``context`` holds:
      - ``board``: the 8x8 array after the move (and opponent reply).
      - ``side_to_move``: the side to move on the projected board.
      - ``captured_piece``: the piece captured by the candidate (if any).
      - ``opponent_in_check``: whether the opponent king is in check.
      - ``moved_piece_safe``: whether the moved piece can be captured next reply.

    Returns a dict with ``feasible``, ``hard_violations``, ``soft_violations``,
    ``total_violation``, ``cost``, ``cost_breakdown``.
    """
    hard: list[str] = []
    soft: list[str] = []
    cost = 0.5  # neutral baseline; adjustments move it up or down

    ctx = projected.context or {}
    board = ctx.get("board")
    side_to_move = ctx.get("side_to_move", "white")
    captured_piece = ctx.get("captured_piece")
    color = candidate.get("color", side_to_move)
    opponent = _opponent(color)
    to_sq = candidate.get("to_square", "")

    # --- Hard: king safety (temporal) ---
    if board is not None and is_king_in_check(board, color):
        hard.append("king_safety: own king left in check after move")

    # --- Hard: no king capture ---
    if captured_piece is not None and _piece_type_of(captured_piece) == "K":
        hard.append("legality: cannot capture the opposing king")

    # --- Terminal: checkmate or stalemate on projected board ---
    if board is not None and (is_checkmate(board, side_to_move) or is_stalemate(board, side_to_move)):
        # If it's the opponent who is checkmated, that's a win (still feasible).
        if is_checkmate(board, side_to_move) and side_to_move != color:
            pass  # opponent checkmated = good
        else:
            feasible = False
            hard.append("terminal: position is checkmate or stalemate")
    else:
        feasible = True

    # --- Soft: check given (is the opponent in check on the projected board?) ---
    opponent_in_check = board is not None and is_king_in_check(board, opponent)
    if opponent_in_check:
        cost -= 0.2  # giving check is good
    else:
        soft.append("tempo: no check given")

    # --- Soft: material balance ---
    if captured_piece is not None:
        captured_val = PIECE_VALUES.get(captured_piece, 0)
        cost -= min(1.0, captured_val / 900.0) * 0.3
    else:
        soft.append("material: no capture")

    # --- Soft: piece safety (can the opponent capture the just-moved piece?) ---
    moved_piece_safe = True
    if board is not None and to_sq:
        moved_piece_safe = not is_square_attacked(board, to_sq, opponent)
    if not moved_piece_safe:
        cost += 0.2
        soft.append("safety: moved piece can be captured next reply")
    else:
        soft.append("safety: moved piece safe")

    total_hard_violation = 1.0 if hard else 0.0
    total_soft_violation = min(1.0, len(soft) / 3.0)
    raw = total_hard_violation + total_soft_violation
    total_violation = min(1.0, raw / 2.0)

    return {
        "feasible": feasible,
        "hard_violations": hard,
        "soft_violations": soft,
        "total_violation": round(total_violation, 6),
        "cost": round(max(0.0, min(1.0, cost)), 6),
        "cost_breakdown": {
            "check": round(-0.2 if opponent_in_check else 0.05, 6),
            "material": round(-0.15 if captured_piece else 0.1, 6),
            "safety": round(0.2 if not moved_piece_safe else 0.05, 6),
        },
    }


def _piece_type_of(symbol: str | None) -> str | None:
    if symbol is None:
        return None
    return symbol.upper()

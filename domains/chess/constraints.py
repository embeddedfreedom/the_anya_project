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
"""Chess constraints evaluated on projected Thought Copies (Section 14).

Hard constraints (any violation → candidate infeasible):
- ``c_king_safety``: after the move (and the opponent's reply at deeper
  horizons), the own king must not be capturable.
- ``c_no_king_capture``: a move may not capture the opposing king directly
  (the game ends by checkmate before that).

Legality constraints (piece movement, no own-piece capture) are enforced by
``generate_candidates`` before projection, so they are not re-checked here.

Soft constraints (weighted violation → cost):
- ``c_king_safety_bonus``: castling, king safety, avoiding exposure.
- ``c_check_given``: putting the opponent in check is good.
- ``c_material``: capturing material is good; losing material is bad.
- ``c_piece_safety``: moving to a square the opponent can capture next reply
  is risky.
- ``c_center_control``: occupying or attacking central squares is good.
- ``c_development``: moving pieces from the back rank is good.

The evaluation is deliberately classical: piece values, square tables, and
rule-based heuristics. No neural networks, no gradients, no opening books,
no LLMs.
"""

from __future__ import annotations

from typing import Any

from domains.chess.actions import (
    _color_of,
    _opponent,
    generate_candidates,
    is_checkmate,
    is_king_in_check,
    is_square_attacked,
    is_stalemate,
    piece_at,
)
from domains.chess.objects import piece_value
from core.constraint import Constraint

# ---------------------------------------------------------------------------
# Piece-square tables (Section 14).
# Positive = good for the side to move.  Values are in centipawns (1/100th
# of a pawn).
# ---------------------------------------------------------------------------

# Pawn: encourage advancing, center control, and king safety in endgame.
PAWN_TABLE = [
    [0, 0, 0, 0, 0, 0, 0, 0],
    [5, 10, 10, -20, -20, 10, 10, 5],
    [5, -5, -10, 0, 0, -10, -5, 5],
    [0, 0, 0, 20, 20, 0, 0, 0],
    [5, 5, 10, 25, 25, 10, 5, 5],
    [10, 10, 20, 30, 30, 20, 10, 10],
    [50, 50, 50, 50, 50, 50, 50, 50],
    [0, 0, 0, 0, 0, 0, 0, 0],
]

# Knight: encourage center and outposts.
KNIGHT_TABLE = [
    [-50, -40, -30, -30, -30, -30, -40, -50],
    [-40, -20, 0, 0, 0, 0, -20, -40],
    [-30, 0, 10, 15, 15, 10, 0, -30],
    [-30, 5, 15, 20, 20, 15, 5, -30],
    [-30, 0, 15, 20, 20, 15, 0, -30],
    [-30, 5, 10, 15, 15, 10, 5, -30],
    [-40, -20, 0, 5, 5, 0, -20, -40],
    [-50, -40, -30, -30, -30, -30, -40, -50],
]

# Bishop: encourage diagonals and center.
BISHOP_TABLE = [
    [-20, -10, -10, -10, -10, -10, -10, -20],
    [-10, 0, 0, 0, 0, 0, 0, -10],
    [-10, 0, 5, 10, 10, 5, 0, -10],
    [-10, 5, 5, 10, 10, 5, 5, -10],
    [-10, 0, 10, 10, 10, 10, 0, -10],
    [-10, 10, 10, 10, 10, 10, 10, -10],
    [-10, 5, 0, 0, 0, 0, 5, -10],
    [-20, -10, -10, -10, -10, -10, -10, -20],
]

# Rook: encourage open files and 7th rank.
ROOK_TABLE = [
    [0, 0, 0, 0, 0, 0, 0, 0],
    [5, 10, 10, 10, 10, 10, 10, 5],
    [-5, 0, 0, 0, 0, 0, 0, -5],
    [-5, 0, 0, 0, 0, 0, 0, -5],
    [-5, 0, 0, 0, 0, 0, 0, -5],
    [-5, 0, 0, 0, 0, 0, 0, -5],
    [-5, 0, 0, 0, 0, 0, 0, -5],
    [0, 0, 0, 5, 5, 0, 0, 0],
]

# Queen: encourage center but not too exposed early.
QUEEN_TABLE = [
    [-20, -10, -10, -5, -5, -10, -10, -20],
    [-10, 0, 0, 0, 0, 0, 0, -10],
    [-10, 0, 5, 5, 5, 5, 0, -10],
    [-5, 0, 5, 5, 5, 5, 0, -5],
    [0, 0, 5, 5, 5, 5, 0, -5],
    [-10, 5, 5, 5, 5, 5, 0, -10],
    [-10, 0, 5, 0, 0, 0, 0, -10],
    [-20, -10, -10, -5, -5, -10, -10, -20],
]

# King: early game - stay back; late game - advance.
KING_TABLE_MID = [
    [-30, -40, -40, -50, -50, -40, -40, -30],
    [-30, -40, -40, -50, -50, -40, -40, -30],
    [-30, -40, -40, -50, -50, -40, -40, -30],
    [-30, -40, -40, -50, -50, -40, -40, -30],
    [-20, -30, -30, -40, -40, -30, -30, -20],
    [-10, -20, -20, -20, -20, -20, -20, -10],
    [20, 20, 0, 0, 0, 0, 20, 20],
    [20, 30, 10, 0, 0, 10, 30, 20],
]

KING_TABLE_END = [
    [-50, -40, -30, -20, -20, -30, -40, -50],
    [-30, -20, -10, 0, 0, -10, -20, -30],
    [-30, -10, 20, 30, 30, 20, -10, -30],
    [-30, -10, 30, 40, 40, 30, -10, -30],
    [-30, -10, 30, 40, 40, 30, -10, -30],
    [-30, -10, 20, 30, 30, 20, -10, -30],
    [-30, -30, 0, 0, 0, 0, -30, -30],
    [-50, -30, -30, -30, -30, -30, -30, -50],
]

# Central squares (d4, d5, e4, e5) and their neighbors.
CENTER_SQUARES = {("d", 4), ("d", 5), ("e", 4), ("e", 5)}
CENTER_NEIGHBORS = {("c", 4), ("c", 5), ("d", 3), ("d", 6), ("e", 3), ("e", 6), ("f", 4), ("f", 5)}


def _sq_name_to_coord(square: str) -> tuple[int, int]:
    """Convert algebraic square (e.g. ``"e4"``) to (file_index, rank_index)."""
    file = ord(square[0]) - ord("a")
    rank = int(square[1]) - 1
    return file, rank


def _piece_value(symbol: str | None) -> int:
    return piece_value(symbol)


def _material_balance(board: list[list[str | None]]) -> int:
    """Return (white_material - black_material) in centipawns."""
    white = 0
    black = 0
    for rank in range(8):
        for file in range(8):
            sym = board[rank][file]
            if sym is None:
                continue
            val = _piece_value(sym)
            if sym.isupper():
                white += val
            else:
                black += val
    return white - black


def _count_material(board: list[list[str | None]], color: str) -> int:
    """Total material value for ``color`` (``"white"`` or ``"black"``)."""
    total = 0
    for rank in range(8):
        for file in range(8):
            sym = board[rank][file]
            if sym is None:
                continue
            is_white = sym.isupper()
            if (color == "white") == is_white:
                total += _piece_value(sym)
    return total


def _is_endgame(board: list[list[str | None]]) -> bool:
    """Endgame if neither side has a queen and total minor pieces <= 2."""
    white_queen = black_queen = False
    white_minors = black_minors = 0
    for rank in range(8):
        for file in range(8):
            sym = board[rank][file]
            if sym is None:
                continue
            if sym.upper() == "Q":
                if sym.isupper():
                    white_queen = True
                else:
                    black_queen = True
            elif sym.upper() in ("N", "B"):
                if sym.isupper():
                    white_minors += 1
                else:
                    black_minors += 1
    return not white_queen and not black_queen and (white_minors + black_minors) <= 2


# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------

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
        weight=1.0,
        hard=False,
        source="domain",
        description="putting the opponent in check reduces cost",
    ),
    Constraint(
        id="c_material",
        category="material",
        weight=1.0,
        hard=False,
        source="domain",
        description="capturing material reduces cost; losing material increases it",
    ),
    Constraint(
        id="c_piece_safety",
        category="safety",
        weight=1.0,
        hard=False,
        source="domain",
        description="moving to a square the opponent can capture next reply is risky",
    ),
    Constraint(
        id="c_center_control",
        category="positional",
        weight=0.5,
        hard=False,
        source="domain",
        description="occupying or attacking central squares is good",
    ),
    Constraint(
        id="c_development",
        category="positional",
        weight=0.5,
        hard=False,
        source="domain",
        description="moving pieces from the back rank is good",
    ),
]

CONSTRAINT_BY_ID = {c.id: c for c in CONSTRAINTS}


# ---------------------------------------------------------------------------
# Candidate evaluation
# ---------------------------------------------------------------------------

def evaluate_candidate(
    projected: Any,
    candidate: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    """Check a projected board state against chess constraints.

    ``projected`` is a WorldState whose ``context`` holds:
      - ``board``: the 8x8 array after the move (and opponent reply).
      - ``side_to_move``: the side to move on the projected board (opponent
        after our move).
      - ``captured_piece``: the piece captured by the last projected move.
      - ``captured_piece_by_color``: per-color capture records so an opponent
        reply does not overwrite our candidate's capture.
      - ``concept_versions``: concept versions (unused here).

    Returns a dict with ``feasible``, ``hard_violations``, ``soft_violations``,
    ``total_violation``, ``cost``, ``cost_breakdown``.
    """
    hard: list[str] = []
    soft: list[str] = []

    ctx = projected.context or {}
    board = ctx.get("board")
    side_to_move = ctx.get("side_to_move", "white")
    ep = ctx.get("en_passant_square")
    cr = ctx.get("castling_rights")
    color = candidate.get("color")
    if not color:
        color = _color_of(candidate.get("piece"))
    if not color:
        color = _opponent(side_to_move)
    opponent = _opponent(color)
    from_sq = candidate.get("from_square", "")
    to_sq = candidate.get("to_square", "")
    piece = candidate.get("piece", "")
    promotion = candidate.get("promotion")
    capture_by_color = ctx.get("captured_piece_by_color")
    if isinstance(capture_by_color, dict) and color in capture_by_color:
        captured_piece = capture_by_color.get(color)
    else:
        captured_piece = ctx.get("captured_piece")

    # --- Hard: king safety & no king capture ---
    # On step 1 (side_to_move != color), leaving our own king in check is
    # illegal.  On step 2 (side_to_move == color), the opponent just moved, so
    # being in check means the opponent gave check (handled below as mate or
    # soft threat rather than false-positive self-check).
    if board is not None and side_to_move != color and is_king_in_check(board, color):
        hard.append("king_safety: own king left in check after move")

    if captured_piece is not None and _piece_type_of(captured_piece) == "K":
        hard.append("legality: cannot capture the opposing king")

    # --- Terminal: checkmate or stalemate on projected board ---
    if board is not None:
        if is_checkmate(board, side_to_move, ep, cr):
            if side_to_move != color:
                return {
                    "feasible": True,
                    "hard_violations": [],
                    "soft_violations": [],
                    "total_violation": 0.0,
                    "cost": 0.0,
                    "cost_breakdown": {
                        "check": -0.5,
                        "material": 0.0,
                        "safety": 0.0,
                        "positional": 0.0,
                    },
                }
            return {
                "feasible": len(hard) == 0,
                "hard_violations": hard,
                "soft_violations": ["king_safety: opponent has checkmate"],
                "total_violation": 1.0 if hard else 0.5,
                "cost": 1.0,
                "cost_breakdown": {
                    "check": 0.0,
                    "material": 0.0,
                    "safety": 0.5,
                    "positional": 0.0,
                },
            }
        if is_stalemate(board, side_to_move, ep, cr):
            my_mat = _count_material(board, color)
            opp_mat = _count_material(board, opponent)
            stalemate_cost = 0.85 if my_mat >= opp_mat else 0.45
            return {
                "feasible": len(hard) == 0,
                "hard_violations": hard,
                "soft_violations": ["terminal: stalemate"],
                "total_violation": 1.0 if hard else 0.25,
                "cost": stalemate_cost,
                "cost_breakdown": {
                    "check": 0.0,
                    "material": 0.0,
                    "safety": 0.0,
                    "positional": stalemate_cost - 0.5,
                },
            }

    # --- Initialize cost ---
    cost = 0.5  # neutral baseline
    cost_breakdown: dict[str, float] = {
        "check": 0.0,
        "material": 0.0,
        "safety": 0.0,
        "positional": 0.0,
    }

    if board is None:
        # No board to evaluate; return neutral.
        return {
            "feasible": True,
            "hard_violations": [],
            "soft_violations": [],
            "total_violation": 0.0,
            "cost": 0.5,
            "cost_breakdown": dict(cost_breakdown),
        }

    # --- Soft: check given ---
    opponent_in_check = is_king_in_check(board, opponent)
    if opponent_in_check:
        check_delta = -0.25
    else:
        check_delta = 0.05
    cost += check_delta
    cost_breakdown["check"] = round(check_delta, 6)

    # --- Soft: material balance (absolute position evaluation) ---
    my_material = _count_material(board, color)
    opp_material = _count_material(board, opponent)
    material_balance = my_material - opp_material
    # Normalize: full material for a side is ~3900 cp (without king).
    # Map +/- 3900 to +/- 0.4 cost.
    material_score = material_balance / 3900.0
    material_delta = -material_score * 0.4
    cost += material_delta
    cost_breakdown["material"] = round(material_delta, 6)

    # Also add explicit capture bonus from the candidate itself.
    # Capturing material is heavily rewarded - a free pawn should be obvious.
    if captured_piece is not None:
        captured_val = _piece_value(captured_piece)
        capture_bonus = min(0.8, captured_val / 100.0 * 0.3)
        cost -= capture_bonus
        cost_breakdown["material"] = round(
            cost_breakdown["material"] - capture_bonus, 6
        )

    # --- Soft: piece activity - reward pieces that attack enemy pieces ---
    activity_bonus = 0.0
    if board is not None and to_sq:
        # Count enemy pieces attacked by the moved piece on its new square
        targets = generate_candidates(board, color, ep, cr)
        for tc in targets:
            if tc.get("from_square") == to_sq:
                target_sq = tc.get("to_square", "")
                target_piece = piece_at(board, target_sq)
                if target_piece is not None and _color_of(target_piece) == opponent:
                    activity_bonus += 0.08  # Each attacked enemy piece is good
    cost -= activity_bonus
    cost_breakdown["positional"] = round(cost_breakdown["positional"] - activity_bonus, 6)

    # --- Soft: piece safety ---
    if to_sq:
        occupant = piece_at(board, to_sq)
        moved_piece_present = (
            occupant is not None and _color_of(occupant) == color
        )
        moved_piece_safe = moved_piece_present and not is_square_attacked(
            board, to_sq, opponent
        )
    else:
        moved_piece_safe = True
    if not moved_piece_safe:
        cost += 0.25
        cost_breakdown["safety"] = 0.25
        soft.append("safety: moved piece can be captured next reply")
    else:
        cost -= 0.05
        cost_breakdown["safety"] = -0.05

    # --- Soft: center control ---
    center_bonus = 0.0
    if to_sq:
        f, r = _sq_name_to_coord(to_sq)
        if (chr(ord("a") + f), r + 1) in CENTER_SQUARES:
            center_bonus += 0.10
        elif (chr(ord("a") + f), r + 1) in CENTER_NEIGHBORS:
            center_bonus += 0.05
        # Also reward attacking center squares
        for fsq in ("d4", "d5", "e4", "e5"):
            if is_square_attacked(board, fsq, color):
                center_bonus += 0.02
    cost -= center_bonus
    cost_breakdown["positional"] = round(cost_breakdown["positional"] - center_bonus, 6)

    # --- Soft: development (moving pieces off back rank) ---
    development_bonus = 0.0
    if from_sq and to_sq:
        _f_from, r_from = _sq_name_to_coord(from_sq)
        _f_to, r_to = _sq_name_to_coord(to_sq)
        back_rank = 0 if color == "white" else 7
        if r_from == back_rank and r_to != back_rank:
            development_bonus += 0.10
            cost -= development_bonus
    cost_breakdown["positional"] = round(
        cost_breakdown["positional"] - development_bonus, 6
    )

    # --- Soft: castling bonus ---
    if promotion == "castle_kingside" or promotion == "castle_queenside":
        cost -= 0.20
        cost_breakdown["positional"] = round(cost_breakdown["positional"] - 0.20, 6)

    # --- Soft: opponent check threat after reply ---
    if side_to_move == color and is_king_in_check(board, color):
        cost += 0.15
        cost_breakdown["safety"] = round(cost_breakdown["safety"] + 0.15, 6)
        soft.append("safety: opponent can give check")

    # --- Soft: repetition avoidance ---
    pos_history = ctx.get("position_history") or []
    step1_key = (ctx.get("last_position_key_by_color") or {}).get(color)
    if step1_key and pos_history.count(step1_key) >= 2:
        repeat_penalty = min(0.50, 0.30 + 0.10 * (pos_history.count(step1_key) - 2))
        cost += repeat_penalty
        cost_breakdown["positional"] = round(
            cost_breakdown["positional"] + repeat_penalty, 6
        )
        soft.append("positional: repeats prior position")

    # --- Normalize cost to [0, 1] ---
    cost = max(0.0, min(1.0, cost))

    # --- Total violation ---
    total_hard_violation = 1.0 if hard else 0.0
    total_soft_violation = min(1.0, len(soft) / 4.0)  # up to 4 soft categories
    raw = total_hard_violation + total_soft_violation
    total_violation = min(1.0, raw / 2.0)

    return {
        "feasible": len(hard) == 0,
        "hard_violations": hard,
        "soft_violations": soft,
        "total_violation": round(total_violation, 6),
        "cost": round(cost, 6),
        "cost_breakdown": {k: round(v, 6) for k, v in cost_breakdown.items()},
    }


def _piece_type_of(symbol: str | None) -> str | None:
    if symbol is None:
        return None
    return symbol.upper()

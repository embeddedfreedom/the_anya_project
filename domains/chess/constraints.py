"""Chess constraints: legality rules evaluated on Thought Copies.

Hard constraints: king not in check, destination not friendly, piece belongs
to side to move. Soft constraints: king safety, center control (hand-tuned,
never learned).
"""

from typing import Any

from core.constraint import Constraint
from core.copy import WorldState

from domains.chess.actions import piece_at, square_to_coords, coords_to_square, occupied_by

CONSTRAINTS = [
    Constraint(
        id="king_not_in_check",
        category="legality",
        weight=1.0,
        hard=True,
        source="domain",
        description="side that just moved must not leave its king in check",
    ),
    Constraint(
        id="destination_not_friendly",
        category="legality",
        weight=1.0,
        hard=True,
        source="domain",
        description="destination square must not contain a friendly piece",
    ),
    Constraint(
        id="piece_belongs_to_side",
        category="legality",
        weight=1.0,
        hard=True,
        source="domain",
        description="moved piece must belong to side to move",
    ),
    Constraint(
        id="king_safety",
        category="strategic",
        weight=0.3,
        hard=False,
        source="domain",
        description="king should not be exposed to attack",
    ),
    Constraint(
        id="center_control",
        category="strategic",
        weight=0.2,
        hard=False,
        source="domain",
        description="pieces should control central squares",
    ),
]


def evaluate_candidate(
    projected: WorldState,
    candidate: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    """Check a projected chess state against constraints.

    The deep legality check (king in check after the move) is performed
    here by inspecting the projected board. Soft constraints are scored
    but never make a candidate infeasible.
    """
    hard: list[str] = []
    soft: list[str] = []
    soft_score = 0.0

    # After apply_candidate switches side_to_move, the side that just moved
    # is the opponent of the current side_to_move.
    current_side = projected.context.get("side_to_move", "white")
    moved_side = "black" if current_side == "white" else "white"
    king_square = _find_king(projected, moved_side)

    if king_square is None:
        hard.append(f"legality: {moved_side} king not found on board")
    else:
        attacker_color = "white" if moved_side == "black" else "black"
        if _square_attacked(projected, king_square, attacker_color):
            hard.append(f"legality: {moved_side} king in check at {king_square}")

    # Soft: king safety — count enemy pieces adjacent or attacking near king.
    if king_square is not None:
        attacker_color = "white" if moved_side == "black" else "black"
        near = _count_enemy_near_king(projected, king_square, attacker_color)
        if near > 0:
            soft.append(
                f"strategic: {near} enemy piece(s) near {moved_side} king"
            )
            soft_score += 0.1 * near

    return {
        "feasible": len(hard) == 0,
        "hard_violations": hard,
        "soft_violations": soft,
        "soft_score": soft_score,
    }


def _find_king(world: WorldState, color: str) -> str | None:
    for obj in world.objects.values():
        state = obj.domain_state
        if state.get("piece_type") == "king" and state.get("color") == color:
            return state.get("square")
    return None


def _square_attacked(world: WorldState, square: str, by_color: str) -> bool:
    """Determine if ``square`` is attacked by any piece of ``by_color``."""
    f, r = square_to_coords(square)

    # Pawn attacks (white moves up the board, black moves down).
    dir_ = -1 if by_color == "white" else 1
    for df in (-1, 1):
        nf, nr = f + df, r + dir_
        if 0 <= nf < 8 and 0 <= nr < 8:
            target = coords_to_square(nf, nr)
            p = piece_at(world, target)
            if (
                p is not None
                and p.domain_state.get("piece_type") == "pawn"
                and p.domain_state.get("color") == by_color
            ):
                return True

    # Knight attacks.
    for df, dr in [(2, 1), (2, -1), (-2, 1), (-2, -1),
                   (1, 2), (1, -2), (-1, 2), (-1, -2)]:
        nf, nr = f + df, r + dr
        if 0 <= nf < 8 and 0 <= nr < 8:
            target = coords_to_square(nf, nr)
            p = piece_at(world, target)
            if (
                p is not None
                and p.domain_state.get("piece_type") == "knight"
                and p.domain_state.get("color") == by_color
            ):
                return True

    # King attacks (adjacent squares).
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            if df == 0 and dr == 0:
                continue
            nf, nr = f + df, r + dr
            if 0 <= nf < 8 and 0 <= nr < 8:
                target = coords_to_square(nf, nr)
                p = piece_at(world, target)
                if (
                    p is not None
                    and p.domain_state.get("piece_type") == "king"
                    and p.domain_state.get("color") == by_color
                ):
                    return True

    # Sliding attacks along rays.
    ray_dirs = {
        "rook": [(1, 0), (-1, 0), (0, 1), (0, -1)],
        "bishop": [(1, 1), (1, -1), (-1, 1), (-1, -1)],
        "queen": [(1, 0), (-1, 0), (0, 1), (0, -1),
                  (1, 1), (1, -1), (-1, 1), (-1, -1)],
    }
    for ptype, dirs in ray_dirs.items():
        for df, dr in dirs:
            for dist in range(1, 8):
                nf, nr = f + df * dist, r + dr * dist
                if not (0 <= nf < 8 and 0 <= nr < 8):
                    break
                target = coords_to_square(nf, nr)
                p = piece_at(world, target)
                if p is not None:
                    if (
                        p.domain_state.get("piece_type") == ptype
                        and p.domain_state.get("color") == by_color
                    ):
                        return True
                    break  # blocked by any piece

    return False


def _count_enemy_near_king(
    world: WorldState, king_square: str, enemy_color: str
) -> int:
    """Count enemy pieces within one square of the king."""
    f, r = square_to_coords(king_square)
    count = 0
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            if df == 0 and dr == 0:
                continue
            nf, nr = f + df, r + dr
            if 0 <= nf < 8 and 0 <= nr < 8:
                target = coords_to_square(nf, nr)
                p = piece_at(world, target)
                if p is not None and p.domain_state.get("color") == enemy_color:
                    count += 1
    return count

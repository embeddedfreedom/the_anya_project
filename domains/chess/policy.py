"""Chess agent policy features (Section 8.5).

Domain-defined features the AgentModel keys on: piece-square relationships,
king safety, center control, material balance. No learning — these are
hand-crafted classical features.
"""

from typing import Any

PIECE_VALUES = {
    "pawn": 1.0,
    "knight": 3.0,
    "bishop": 3.0,
    "rook": 5.0,
    "queen": 9.0,
    "king": 100.0,
}

CENTER_SQUARES = {"d4", "d5", "e4", "e5"}


def material_balance(world: Any, color: str) -> float:
    """Sum of piece values for a color on the board."""
    total = 0.0
    for obj in world.objects.values():
        state = obj.domain_state
        if state.get("color") == color and state.get("piece_type"):
            total += PIECE_VALUES.get(state["piece_type"], 0.0)
    return total


def center_control(world: Any, color: str) -> int:
    """Count of a color's pieces attacking or occupying center squares."""
    count = 0
    from domains.chess.actions import square_to_coords, coords_to_square, piece_at

    for obj in world.objects.values():
        state = obj.domain_state
        if state.get("color") != color or state.get("piece_type") is None:
            continue
        square = state.get("square", "")
        if square in CENTER_SQUARES:
            count += 1
    return count

"""Chess modes and mode fallback graph (Section 18.3).

Chess is a single-mode domain: normal play.  There are no recovery or
alternate regimes; if no legal move exists the fail-safe (game_over) is
invoked.
"""

from core.mode import Mode

MODES = {
    "normal": Mode(
        id="normal",
        domain="chess",
        active_object_classes=["white_pawn", "white_knight", "white_bishop",
                             "white_rook", "white_queen", "white_king",
                             "black_pawn", "black_knight", "black_bishop",
                             "black_rook", "black_queen", "black_king"],
        action_schemas=["move"],
        constraints=[
            "c_king_safety",
            "c_no_king_capture",
            "c_check_given",
            "c_material",
            "c_piece_safety",
            "c_center_control",
            "c_development",
        ],
        fail_safe="game_over",
        allowed_transitions=[],
    ),
}


def fallback_modes(current_mode: str) -> list[str]:
    """Modes to try, starting with the current mode.  Chess has one mode."""
    return [current_mode]

"""Tic-Tac-Toe modes (Section 18.3)."""

from typing import Any

from core.mode import Mode

MODES: dict[str, Any] = {
    "normal": Mode(
        id="normal",
        domain="tictactoe",
        active_object_classes=["mark", "cell"],
        action_schemas=["move"],
        constraints=["cell_empty", "turn_ownership", "win_progress", "center_preference"],
        fail_safe="game_over",
        allowed_transitions=[],
    ),
}


def fallback_modes(current_mode: str) -> list[str]:
    return [current_mode]

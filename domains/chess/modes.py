"""Chess modes and mode graph (Section 18.3).

Modes: normal, time_pressure. Transitions: normal -> time_pressure when
think-time budget is low; time_pressure -> normal when budget recovers.
"""

from typing import Any

from core.mode import Mode

MODES: dict[str, Mode] = {
    "normal": Mode(
        id="normal",
        domain="chess",
        active_object_classes=["piece", "square"],
        action_schemas=["move"],
        constraints=[
            "king_not_in_check",
            "destination_not_friendly",
            "piece_belongs_to_side",
            "king_safety",
            "center_control",
        ],
        fail_safe="resign_with_reason",
        allowed_transitions=["time_pressure"],
    ),
    "time_pressure": Mode(
        id="time_pressure",
        domain="chess",
        active_object_classes=["piece", "square"],
        action_schemas=["move"],
        constraints=[
            "king_not_in_check",
            "destination_not_friendly",
            "piece_belongs_to_side",
        ],
        fail_safe="resign_with_reason",
        allowed_transitions=["normal"],
    ),
}


def fallback_modes(current_mode: str) -> list[str]:
    """Modes to try, starting with the current mode."""
    if current_mode == "normal":
        return ["normal", "time_pressure"]
    return [current_mode]

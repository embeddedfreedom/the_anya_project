"""Scheduling modes and mode fallback graph (Section 18.6)."""

from core.mode import Mode

MODES = {
    "normal": Mode(
        id="normal",
        domain="scheduling",
        active_object_classes=["job", "resource"],
        action_schemas=["move", "stop"],
        constraints=["c_completion", "c_deadline", "c_availability", "c_conflict"],
        fail_safe="freeze_schedule",
        allowed_transitions=["recovery"],
    ),
    "recovery": Mode(
        id="recovery",
        domain="scheduling",
        active_object_classes=["job", "resource"],
        action_schemas=["move", "stop"],
        constraints=["c_completion", "c_deadline", "c_availability", "c_conflict"],
        fail_safe="freeze_schedule",
        allowed_transitions=["normal"],
    ),
}


def fallback_modes(current_mode: str) -> list[str]:
    """Modes to try, starting with the current mode."""
    if current_mode == "normal":
        return ["normal", "recovery"]
    return [current_mode]

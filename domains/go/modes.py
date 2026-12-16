"""Go modes (Section 18.3)."""

from typing import Any

from core.mode import Mode

MODES: dict[str, Any] = {
    "normal": Mode(
        id="normal",
        domain="go",
        active_object_classes=["stone", "intersection"],
        action_schemas=["move"],
        constraints=["no_suicide", "ko_rule"],
        fail_safe="pass_or_resign",
        allowed_transitions=["byoyomi"],
    ),
    "byoyomi": Mode(
        id="byoyomi",
        domain="go",
        active_object_classes=["stone", "intersection"],
        action_schemas=["move"],
        constraints=["no_suicide", "ko_rule"],
        fail_safe="pass_or_resign",
        allowed_transitions=["normal"],
    ),
}


def fallback_modes(current_mode: str) -> list[str]:
    if current_mode == "normal":
        return ["normal", "byoyomi"]
    return [current_mode]

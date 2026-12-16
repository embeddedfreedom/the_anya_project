"""AV modes (Section 18.3)."""

from typing import Any

from core.mode import Mode

MODES: dict[str, Any] = {
    "normal": Mode(
        id="normal",
        domain="av",
        active_object_classes=["vehicle", "pedestrian", "traffic_light"],
        action_schemas=["move", "rotate", "stop", "mode_switch"],
        constraints=["collision_avoidance", "speed_limit",
                     "traffic_light", "comfort"],
        fail_safe="controlled_stop",
        allowed_transitions=["cautious", "emergency_stop"],
    ),
    "cautious": Mode(
        id="cautious",
        domain="av",
        active_object_classes=["vehicle", "pedestrian", "traffic_light"],
        action_schemas=["move", "rotate", "stop", "mode_switch"],
        constraints=["collision_avoidance", "speed_limit",
                     "traffic_light", "comfort"],
        fail_safe="controlled_stop",
        allowed_transitions=["normal", "emergency_stop"],
    ),
    "emergency_stop": Mode(
        id="emergency_stop",
        domain="av",
        active_object_classes=["vehicle", "pedestrian", "traffic_light"],
        action_schemas=["stop"],
        constraints=["collision_avoidance"],
        fail_safe="controlled_stop",
        allowed_transitions=["normal"],
    ),
}


def fallback_modes(current_mode: str) -> list[str]:
    if current_mode == "normal":
        return ["normal", "cautious", "emergency_stop"]
    return [current_mode]

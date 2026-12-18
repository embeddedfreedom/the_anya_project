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

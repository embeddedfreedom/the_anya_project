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

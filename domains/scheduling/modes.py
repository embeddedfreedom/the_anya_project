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

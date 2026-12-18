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
"""Maze modes and mode fallback graph (Section 18.3).

Maze is a single-mode domain: explore. If no move is possible, the
fail-safe (freeze_at_position) is invoked.
"""

from core.mode import Mode

MODES = {
    "explore": Mode(
        id="explore",
        domain="maze",
        active_object_classes=["agent", "wall", "exit"],
        action_schemas=["move_up", "move_down", "move_left", "move_right", "stop"],
        constraints=["c_wall_collision", "c_distance_to_exit", "c_step_cost"],
        fail_safe="freeze_at_position",
        allowed_transitions=[],
    ),
}


def fallback_modes(current_mode: str) -> list:
    """Modes to try, starting with the current mode."""
    if current_mode == "explore":
        return ["explore"]
    return [current_mode]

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
"""Chess agent policy features (Section 8.5).

Domain-defined features the AgentModel keys on: piece-square relationships,
king safety, center control, material balance. No learning — these are
hand-crafted classical features.
"""

from typing import Any

PIECE_VALUES = {
    "pawn": 1.0,
    "knight": 3.0,
    "bishop": 3.0,
    "rook": 5.0,
    "queen": 9.0,
    "king": 100.0,
}

CENTER_SQUARES = {"d4", "d5", "e4", "e5"}


def material_balance(world: Any, color: str) -> float:
    """Sum of piece values for a color on the board."""
    total = 0.0
    for obj in world.objects.values():
        state = obj.domain_state
        if state.get("color") == color and state.get("piece_type"):
            total += PIECE_VALUES.get(state["piece_type"], 0.0)
    return total


def center_control(world: Any, color: str) -> int:
    """Count of a color's pieces occupying center squares."""
    count = 0
    for obj in world.objects.values():
        state = obj.domain_state
        if state.get("color") != color or state.get("piece_type") is None:
            continue
        if state.get("square") in CENTER_SQUARES:
            count += 1
    return count

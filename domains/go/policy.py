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
"""Go agent policy features (Section 8.5)."""

TERRITORY_WEIGHT = 1.0
INFLUENCE_WEIGHT = 0.5


def estimate_territory(world: Any, color: str) -> float:
    """Hand-crafted estimate of territory controlled by a color."""
    return 0.0  # placeholder — classical territory counting, no learning

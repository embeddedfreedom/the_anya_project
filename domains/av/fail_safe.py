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
"""AV fail-safe: controlled stop in current lane (Section 19.5)."""

from typing import Any

from core.copy import WorldState


def controlled_stop(world: WorldState) -> dict[str, Any]:
    return {
        "invoked": True,
        "hook": "controlled_stop",
        "result": "controlled_stop",
        "message": "controlled stop in current lane, hazard lights, "
                   "human handover after 10 s stopped",
        "side_to_move": world.context.get("side_to_move", "unknown"),
    }

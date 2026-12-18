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
"""AV fail-safe: controlled stop in current lane (Section 19.5).

Applies a controlled stop to the ego vehicle: zero velocity, hazard lights,
and a message indicating human handover after 10 seconds stopped.
"""

from typing import Any

from core.copy import WorldState


def controlled_stop(world: WorldState) -> dict[str, Any]:
    """Bring the ego vehicle to a controlled stop.

    Mutates the provided (Thought Copy) world: sets ego velocity to zero
    and status to "stopped".  Returns a fail-safe result dict.
    """
    ego_id = world.context.get("ego_id", "ego")
    ego = world.objects.get(ego_id)
    if ego is not None and ego.kinematics is not None:
        ego.kinematics["velocity"] = (0.0, 0.0)
        ego.domain_state["status"] = "stopped"

    return {
        "invoked": True,
        "hook": "controlled_stop",
        "result": "controlled_stop",
        "message": (
            "controlled stop in current lane, hazard lights, "
            "human handover after 10 s stopped"
        ),
        "side_to_move": world.context.get("side_to_move", "unknown"),
        "ego_id": ego_id,
    }

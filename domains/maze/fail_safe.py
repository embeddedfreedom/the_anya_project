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
"""Maze fail-safe hook: freeze at current position (Section 19.5).

When no feasible candidate exists (e.g., agent is surrounded by walls),
the fail-safe freezes the agent in place and reports the situation.
"""

from typing import Any

from core.copy import WorldState


def freeze_at_position(world: WorldState) -> dict[str, Any]:
    """Fail-safe hook: freeze the agent at its current position."""
    ctx = world.context or {}
    agent_pos = ctx.get("agent_pos", "unknown")

    return {
        "invoked": True,
        "hook": "freeze_at_position",
        "result": "frozen",
        "message": f"freeze at position {agent_pos}; no feasible move",
        "reason": "no feasible candidate in any mode",
        "agent_pos": agent_pos,
    }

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

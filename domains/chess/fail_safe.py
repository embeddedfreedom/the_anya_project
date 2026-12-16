"""Chess fail-safe: resign with reason, never emit an illegal move.

Section 19.5: the hook receives the full world snapshot, the trace so far,
and a reason string. It must return a result, never None.
"""

from typing import Any

from core.copy import WorldState


def resign_with_reason(world: WorldState) -> dict[str, Any]:
    return {
        "invoked": True,
        "hook": "resign_with_reason",
        "result": "resign",
        "message": "no legal move found; resign with reason and position",
        "side_to_move": world.context.get("side_to_move", "unknown"),
    }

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

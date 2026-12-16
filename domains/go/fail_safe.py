"""Go fail-safe: pass if legal, otherwise resign."""

from typing import Any

from core.copy import WorldState


def pass_or_resign(world: WorldState) -> dict[str, Any]:
    return {
        "invoked": True,
        "hook": "pass_or_resign",
        "result": "pass_or_resign",
        "message": "pass if legal, otherwise resign with reason and position",
        "side_to_move": world.context.get("side_to_move", "unknown"),
    }

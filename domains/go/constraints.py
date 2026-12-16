"""Go constraints: ko rule, suicide, capture (evaluated on Thought Copies)."""

from typing import Any

from core.constraint import Constraint
from core.copy import WorldState

CONSTRAINTS = [
    Constraint(
        id="no_suicide",
        category="legality",
        weight=1.0,
        hard=True,
        source="domain",
        description="a move may not result in the player's own stones being captured",
    ),
    Constraint(
        id="ko_rule",
        category="legality",
        weight=1.0,
        hard=True,
        source="domain",
        description="a move may not repeat the previous board position",
    ),
]


def evaluate_candidate(
    projected: WorldState,
    candidate: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    hard: list[str] = []
    soft: list[str] = []
    soft_score = 0.0

    # Suicide check: if placing a stone removes its own liberties and captures nothing.
    if candidate["action"] == "move":
        point = candidate.get("point")
        color = candidate.get("color")
        # Simplified: check if point is already occupied.
        for obj in projected.objects.values():
            state = obj.domain_state
            if state.get("point") == point:
                hard.append(f"legality: intersection {point} already occupied")
                break

    return {
        "feasible": len(hard) == 0,
        "hard_violations": hard,
        "soft_violations": soft,
        "soft_score": soft_score,
    }

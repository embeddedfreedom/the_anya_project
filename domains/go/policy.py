"""Go agent policy features (Section 8.5)."""

TERRITORY_WEIGHT = 1.0
INFLUENCE_WEIGHT = 0.5


def estimate_territory(world: Any, color: str) -> float:
    """Hand-crafted estimate of territory controlled by a color."""
    return 0.0  # placeholder — classical territory counting, no learning

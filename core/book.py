"""Block 2: Object Book minima (Sections 6.1 and 6.3).

Implements the exact-token symbolic matching path. Signature matching,
composition, version history, and persistence are later phases.
"""

from dataclasses import dataclass, field
from typing import Any

from core.object import Object


@dataclass
class Concept:
    name: str
    version: int = 1
    status: str = "active"  # active | provisional | disputed | retired
    source: str = "human_taught"  # human_taught | autonomously_induced | composed
    class_type: str = "object"  # object | agent | context_fact | hazard

    signature_templates: dict[str, Any] = field(default_factory=dict)
    signature_valid: dict[str, bool] = field(default_factory=dict)
    signature_weights: dict[str, float] = field(default_factory=dict)
    distance_threshold: float = 0.3
    min_confidence: float = 0.5

    properties: dict[str, Any] = field(default_factory=dict)
    allowed_actions: list[str] = field(default_factory=list)
    human_rule: str | None = None
    composition: dict[str, Any] | None = None
    generator_spec: dict[str, Any] | None = None
    recognizer_spec: dict[str, Any] | None = None
    inherited_properties: dict[str, Any] = field(default_factory=dict)
    overrides: list[str] = field(default_factory=list)

    version_history: list[dict[str, Any]] = field(default_factory=list)
    created_at: float = 0.0
    updated_at: float = 0.0
    valid_until: float | None = None
    validation_stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class MatchResult:
    status: str  # MATCH | UNKNOWN | DISPUTED
    concept: Concept | None = None
    confidence: float = 0.0
    alternatives: list[tuple[str, float]] = field(default_factory=list)
    candidates: list[tuple[str, float]] = field(default_factory=list)


class ObjectBook:
    def __init__(self, concepts: list[Concept] | None = None):
        self.concepts: dict[str, Concept] = {c.name: c for c in (concepts or [])}

    def add(self, concept: Concept) -> None:
        self.concepts[concept.name] = concept

    def active_concepts(self) -> list[Concept]:
        return [c for c in self.concepts.values() if c.status == "active"]

    def classify(self, obj: Object) -> MatchResult:
        """Exact-token symbolic path (Section 6.3): confidence 1.0.

        The token is ``obj.class_name`` as emitted by the reader. No
        domain-specific ``domain_state`` key is read by the core.
        """
        token = obj.class_name
        concept = self.concepts.get(token)
        if concept is None or concept.status != "active":
            return MatchResult(status="UNKNOWN")
        return MatchResult(status="MATCH", concept=concept, confidence=1.0)

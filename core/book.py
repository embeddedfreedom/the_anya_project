"""Block 2: Object Book (Sections 6.1-6.4).

Named concepts, signature templates, thresholds, versioning.

Matching paths:

- Symbolic / predicate concepts: exact token emitted by the reader
  (``obj.class_name``) with confidence 1.0.
- Signature concepts: combined confidence over valid signature channels
  using the weighted-L2 distance metric (Section 11.5).
- If no signature channel is valid, combined confidence is 0.0.
- Top two candidates within 0.05 confidence => DISPUTED.
- Deterministic ordering: confidence desc, specificity desc, concept name asc.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.object import Object
from core.signature import (
    DEFAULT_DISTANCE_THRESHOLD,
    DEFAULT_MIN_CONFIDENCE,
    channel_confidence,
    channel_distance,
    combined_confidence,
)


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
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD
    min_confidence: float = DEFAULT_MIN_CONFIDENCE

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

    def _has_valid_signature_channel(self) -> bool:
        return any(
            self.signature_valid.get(name, False)
            for name in self.signature_templates
        )

    def _specificity(self) -> int:
        """Specificity = constrained properties + valid signature channels + predicates."""
        count = len(self.properties)
        count += sum(1 for v in self.signature_valid.values() if v)
        if self.human_rule is not None:
            count += 1
        if self.recognizer_spec is not None:
            count += 1
        return count


@dataclass
class MatchResult:
    status: str  # MATCH | UNKNOWN | DISPUTED
    concept: Concept | None = None
    confidence: float = 0.0
    alternatives: list[tuple[str, float]] = field(default_factory=list)
    candidates: list[tuple[str, float]] = field(default_factory=list)
    provisional: bool = False


class ObjectBook:
    def __init__(self, concepts: list[Concept] | None = None):
        self.concepts: dict[str, Concept] = {c.name: c for c in (concepts or [])}

    def add(self, concept: Concept) -> None:
        self.concepts[concept.name] = concept

    def active_concepts(self) -> list[Concept]:
        return [c for c in self.concepts.values() if c.status == "active"]

    def classify(self, obj: Object) -> MatchResult:
        """Match an object against active concepts (Section 6.3).

        Returns MATCH, UNKNOWN, or DISPUTED with confidence and alternatives.
        """
        candidates: list[tuple[Concept, float]] = []

        # Section 6.2: provisional concepts may still be used for recognition.
        for concept in self.concepts.values():
            if concept.status not in ("active", "provisional"):
                continue
            confidence = self._combined_confidence(obj, concept)
            if confidence >= concept.min_confidence:
                candidates.append((concept, confidence))

        # Sort: confidence desc, specificity desc, name asc (deterministic).
        candidates.sort(
            key=lambda item: (-item[1], -item[0]._specificity(), item[0].name)
        )

        if not candidates:
            return MatchResult(status="UNKNOWN")

        if len(candidates) >= 2:
            top_conf = candidates[0][1]
            second_conf = candidates[1][1]
            if top_conf - second_conf < 0.05:
                return MatchResult(
                    status="DISPUTED",
                    candidates=[(c.name, conf) for c, conf in candidates[:2]],
                    alternatives=[(c.name, conf) for c, conf in candidates[1:3]],
                )

        top_concept, top_conf = candidates[0]
        alternatives = [(c.name, conf) for c, conf in candidates[1:3]]
        return MatchResult(
            status="MATCH",
            concept=top_concept,
            confidence=top_conf,
            alternatives=alternatives,
            provisional=(top_concept.status == "provisional"),
        )

    def _combined_confidence(
        self, obj: Object, concept: Concept
    ) -> float:
        """Combined confidence for a concept against an object (Section 6.3)."""

        has_templates = bool(concept.signature_templates)
        has_valid = concept._has_valid_signature_channel()

        if has_templates and not has_valid:
            # Concept declares signature channels but none are valid;
            # it cannot be recognized through signatures.
            return 0.0

        if not has_templates:
            # Symbolic / predicate path: exact token match (class_name).
            # A concept with no signature channels is matched by token only.
            if obj.class_name == concept.name:
                return 1.0
            # Predicate concepts (recognizer_spec) would be evaluated here;
            # the AST interpreter is part of the teacher phase (Section 9.6).
            return 0.0

        # Signature path: weighted average over valid signature channels.
        return combined_confidence(
            obj.signature,
            obj.signature_valid,
            concept.signature_templates,
            concept.signature_valid,
            concept.signature_weights,
            concept.distance_threshold,
        )

    def record_version(
        self,
        concept_name: str,
        change_type: str,
        summary: str,
        author: str = "system",
        previous_snapshot: dict[str, Any] | None = None,
    ) -> None:
        """Append a version history entry (Section 6.4)."""
        concept = self.concepts.get(concept_name)
        if concept is None:
            return
        entry: dict[str, Any] = {
            "version": concept.version,
            "change_type": change_type,
            "summary": summary,
            "author": author,
        }
        if previous_snapshot is not None:
            entry["previous_snapshot"] = previous_snapshot
        concept.version_history.append(entry)
        concept.updated_at = __import__("time").time()

    def promote(self, concept_name: str, author: str = "system") -> None:
        """Promote a concept to active status (Section 6.2 source semantics)."""
        concept = self.concepts.get(concept_name)
        if concept is None:
            return
        concept.status = "active"
        self.record_version(
            concept_name, "promote", f"promoted to active by {author}", author
        )

    def retire(self, concept_name: str, author: str = "system") -> None:
        """Retire a concept (Section 6.2 source semantics)."""
        concept = self.concepts.get(concept_name)
        if concept is None:
            return
        concept.status = "retired"
        self.record_version(
            concept_name, "retire", f"retired by {author}", author
        )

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
"""Block 2: Object Book (Sections 6.1-6.4).

Named concepts, signature templates, thresholds, predicate rules, versioning.

Matching paths:

- Symbolic / predicate concepts: exact token emitted by the reader
  (``obj.class_name``) or a compiled teacher rule AST / recognizer spec.
- Signature concepts: combined confidence over valid signature channels
  using the weighted-L2 distance metric (Section 11.5).  A predicate rule on
  a signature concept acts as an additional filter.
- If no signature channel is valid, combined confidence is 0.0.
- Top two candidates within 0.05 confidence => DISPUTED.
- Deterministic ordering: confidence desc, specificity desc, concept name asc.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any

from core.object import Object
from core.signature import (
    DEFAULT_DISTANCE_THRESHOLD,
    DEFAULT_MIN_CONFIDENCE,
    combined_confidence,
)


@dataclass
class Concept:
    name: str
    version: int = 1
    status: str = "active"  # active | provisional | disputed | retired
    source: str = "human_taught"  # human_taught | composed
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
    # Block 2 hardening: behavioral signatures for open-set recognition.
    # An unknown object may not match any signature template but may still
    # behave like a known concept (e.g., "this blob moves like a pedestrian").
    behavioral_signature: dict[str, Any] = field(default_factory=dict)
    behavioral_weight: float = 0.0  # 0.0 = ignore behavior, 1.0 = trust behavior fully
    affordance_match: list[str] = field(default_factory=list)  # affordances required to match
    version_history: list[dict[str, Any]] = field(default_factory=list)
    created_at: float = 0.0
    updated_at: float = 0.0
    valid_until: float | None = None
    validation_stats: dict[str, Any] = field(default_factory=dict)
    # Hardening diagnostics.
    match_count: int = 0
    dispute_count: int = 0
    rejection_count: int = 0

    # Inductive generalisation fields (multi-object, spatiotemporal concepts).
    # supertype: abstract type this concept applies to (e.g. "object", "rigid_body").
    # subtypes: concrete class names this concept was induced from (e.g. ["ball", "wall"]).
    supertype: str | None = None
    subtypes: list[str] = field(default_factory=list)
    # object_slots: number of object variables this concept binds (e.g. 2 for obj_1 hits obj_2).
    object_slots: int = 1
    # temporal_horizon: how many projection steps the concept spans (1 = static snapshot).
    temporal_horizon: int = 1
    # generalized_from: object IDs this concept was induced from (provenance).
    generalized_from: list[str] = field(default_factory=list)
    # proposed_by: "human" (manual) or "induction" (ANYA proposed generalisation).
    proposed_by: str = "human"
    # layer_index: 0 = human-created rule, 1+ = ANYA deduction layers.
    layer_index: int = 0
    # parent_concept: name of the concept this layer was derived from (None for layer 0).
    parent_concept: str | None = None
    # concept_chain: full lineage from human root to this layer (e.g. ["COLLISION", "COLLISION"]).
    concept_chain: list[str] = field(default_factory=list)
    # layer: "human" (rule written by human) or "deduced" (ANYA's generalisation).
    layer: str = "human"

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

    def is_expired(self, now: float | None = None) -> bool:
        """Hardening: concept has expired past its valid_until."""
        if self.valid_until is None:
            return False
        now = time.time() if now is None else float(now)
        return now > float(self.valid_until)

    def record_match(self) -> None:
        self.match_count += 1

    def record_dispute(self) -> None:
        self.dispute_count += 1

    def record_rejection(self) -> None:
        self.rejection_count += 1


@dataclass
class MatchResult:
    status: str  # MATCH | UNKNOWN | DISPUTED
    concept: Concept | None = None
    confidence: float = 0.0
    alternatives: list[tuple[str, float]] = field(default_factory=list)
    candidates: list[tuple[str, float]] = field(default_factory=list)
    provisional: bool = False


def concept_snapshot(concept: Concept) -> dict[str, Any]:
    """Full deep snapshot of a concept for version history (Section 6.4)."""
    return copy.deepcopy(concept.__dict__)


class ObjectBook:
    def __init__(self, concepts: list[Concept] | None = None):
        self.concepts: dict[str, Concept] = {c.name: c for c in (concepts or [])}

    def add(self, concept: Concept) -> None:
        self.concepts[concept.name] = concept

    def active_concepts(self) -> list[Concept]:
        return [
            c
            for c in self.concepts.values()
            if c.status in ("active", "provisional") and not c.is_expired()
        ]

    def classify(
        self,
        obj: Object,
        memory: Any = None,
        domain: str = "",
        episode_id: str | None = None,
        decision_trace_id: str | None = None,
    ) -> MatchResult:
        """Match an object against active/provisional concepts (Section 6.3).

        When a tie leaves the object ``DISPUTED`` and ``memory`` is supplied,
        a ``misclassification`` discrepancy is logged for human review.
        Logging never changes classification behavior.
        """
        candidates: list[tuple[Concept, float]] = []

        for concept in self.concepts.values():
            if concept.status not in ("active", "provisional"):
                continue
            if concept.is_expired():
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
                candidates[0][0].record_dispute()
                candidates[1][0].record_dispute()
                disputed = MatchResult(
                    status="DISPUTED",
                    candidates=[(c.name, conf) for c, conf in candidates[:2]],
                    alternatives=[(c.name, conf) for c, conf in candidates[1:3]],
                )
                if memory is not None:
                    try:
                        memory.log_discrepancy(
                            domain=domain or "object_book",
                            kind="misclassification",
                            severity="warning",
                            episode_id=episode_id,
                            decision_trace_id=decision_trace_id,
                            expected={
                                "status": "MATCH",
                                "object_id": obj.id,
                                "class_name": obj.class_name,
                            },
                            actual={
                                "status": "DISPUTED",
                                "object_id": obj.id,
                                "class_name": obj.class_name,
                                "candidates": [
                                    [name, round(float(conf), 6)]
                                    for name, conf in disputed.candidates
                                ],
                            },
                            context={
                                "object_id": obj.id,
                                "class_name": obj.class_name,
                                "dispute_threshold": 0.05,
                            },
                        )
                    except Exception:
                        pass
                return disputed

        top_concept, top_conf = candidates[0]
        top_concept.record_match()
        alternatives = [(c.name, conf) for c, conf in candidates[1:3]]
        return MatchResult(
            status="MATCH",
            concept=top_concept,
            confidence=top_conf,
            alternatives=alternatives,
            provisional=(top_concept.status == "provisional"),
        )

    def _rule_matches(self, obj: Object, concept: Concept) -> bool:
        """Evaluate predicate rule / recognizer spec when present."""
        if concept.recognizer_spec:
            spec = concept.recognizer_spec
            if isinstance(spec, dict) and "roles" in spec:
                roles = list(spec.get("roles") or [])
                if len(roles) != 1:
                    return False
                try:
                    from core.generalize import match_concept_against_objects

                    return bool(
                        match_concept_against_objects(
                            spec, {roles[0]: obj}, book=self
                        )
                    )
                except Exception:
                    return False
            try:
                from core.teacher import match_rule_spec

                return bool(match_rule_spec(spec, obj, book=self))
            except Exception:
                return False
        if concept.human_rule:
            try:
                from core.teacher import match_rule_against_object, parse_rule

                return bool(
                    match_rule_against_object(
                        parse_rule(concept.human_rule), obj, book=self
                    )
                )
            except Exception:
                pass
            try:
                from core.generalize import _match_generalised_text

                result = _match_generalised_text(
                    concept.human_rule, {"obj_1": obj}
                )
                if result is not None:
                    return result
            except Exception:
                pass
            return False
        return True

    def _combined_confidence(
        self, obj: Object, concept: Concept
    ) -> float:
        """Combined confidence for a concept against an object (Section 6.3)."""
        has_templates = bool(concept.signature_templates)
        has_valid = concept._has_valid_signature_channel()
        has_predicate = bool(concept.recognizer_spec or concept.human_rule)
        rule_ok = self._rule_matches(obj, concept) if has_predicate else True

        if has_templates:
            if not has_valid:
                return 0.0
            confidence = combined_confidence(
                obj.signature,
                obj.signature_valid,
                concept.signature_templates,
                concept.signature_valid,
                concept.signature_weights,
                concept.distance_threshold,
            )
            if confidence <= 0.0:
                return 0.0
            if has_predicate and not rule_ok:
                return 0.0
            return confidence

        if has_predicate:
            if not rule_ok:
                return 0.0
            # A symbolic token match is preferred, but a rule concept may
            # also match an otherwise UNKNOWN token via its predicate AST.
            return 1.0

        # Symbolic path: exact token match with confidence 1.0.
        if obj.class_name == concept.name:
            return 1.0

        # Open-set behavioral fallback: an unknown object that behaves like
        # a known concept can still be recognized (Block 2 hardening).
        behavioral_conf = self._behavioral_match(obj, concept)
        if behavioral_conf > 0.0:
            return behavioral_conf

        return 0.0

    def _behavioral_match(self, obj: Object, concept: Concept) -> float:
        """Open-set behavioral match (Block 2 hardening).

        An object that does not match any signature template or predicate
        rule may still behave like a known concept through its affordances
        and behavioral signature (e.g., "this unknown blob moves like a
        pedestrian").  Returns confidence in [0, 1]; 0.0 if no behavioral
        match is possible.
        """
        if not concept.behavioral_signature and not concept.affordance_match:
            return 0.0
        try:
            weight = max(0.0, min(1.0, float(concept.behavioral_weight)))
        except (TypeError, ValueError):
            weight = 0.0
        if weight <= 0.0:
            return 0.0

        # Check affordance requirements: object must have all required affordances.
        if concept.affordance_match:
            obj_affordances = set(getattr(obj, "affordances", []) or [])
            required = set(concept.affordance_match)
            if not required.issubset(obj_affordances):
                return 0.0

        # Compare behavioral signature using simple key overlap.
        obj_behavior: dict[str, Any] = {}
        # Pull behavioral-relevant fields from domain_state and metadata.
        ds = getattr(obj, "domain_state", {}) or {}
        for key in ("speed", "velocity", "acceleration", "heading", "size", "shape", "color", "material"):
            if key in ds:
                obj_behavior[key] = ds[key]
        meta = getattr(obj, "metadata", {}) or {}
        for key in ("behavior", "motion_pattern", "trajectory_type", "agent_type"):
            if key in meta:
                obj_behavior[key] = meta[key]

        if not concept.behavioral_signature:
            # Only affordance match, no signature to compare.
            return 0.5 * weight

        # Compute simple overlap score between object behavior and concept template.
        matches = 0.0
        total = 0
        for key, template_val in concept.behavioral_signature.items():
            total += 1
            obj_val = obj_behavior.get(key)
            if obj_val is not None:
                # Numeric closeness.
                try:
                    if float(obj_val) == float(template_val):
                        matches += 1.0
                    elif abs(float(obj_val) - float(template_val)) <= 0.1:
                        matches += 0.5
                except (TypeError, ValueError):
                    if str(obj_val) == str(template_val):
                        matches += 1.0

        if total == 0:
            return 0.0
        overlap = matches / total
        return max(0.0, min(1.0, overlap * weight))

    def record_version(
        self,
        concept_name: str,
        change_type: str,
        summary: str,
        author: str = "system",
        previous_snapshot: dict[str, Any] | None = None,
        reason: str = "",
    ) -> None:
        """Append a full-snapshot version entry and increment the version.

        ``previous_snapshot`` should be captured before mutating the concept
        by callers such as :meth:`promote` and :meth:`retire`.  When omitted
        the current concept record is used as the prior snapshot.
        """
        concept = self.concepts.get(concept_name)
        if concept is None:
            return
        snapshot = (
            copy.deepcopy(previous_snapshot)
            if previous_snapshot is not None
            else concept_snapshot(concept)
        )
        new_version = int(concept.version) + 1
        concept.version = new_version
        concept.updated_at = time.time()
        entry: dict[str, Any] = {
            "version": new_version,
            "timestamp": concept.updated_at,
            "change_type": change_type,
            "summary": summary,
            "previous_snapshot": snapshot,
            "author": author,
            "reason": reason or summary,
        }
        concept.version_history.append(entry)

    def restore(
        self,
        concept_name: str,
        version: int,
        author: str = "human",
    ) -> Concept | None:
        """Restore a prior version's fields as a new version entry."""
        concept = self.concepts.get(concept_name)
        if concept is None:
            return None
        target: dict[str, Any] | None = None
        for entry in concept.version_history:
            snapshot = entry.get("previous_snapshot")
            if isinstance(snapshot, dict) and int(snapshot.get("version", -1)) == version:
                target = snapshot
                break
            if int(entry.get("version", -1)) == version:
                # Current-version history entry: reconstruct not available
                # unless stored as previous snapshot above.
                continue
        if target is None:
            raise ValueError(
                f"no snapshot for concept {concept_name!r} version {version}"
            )
        prior = concept_snapshot(concept)
        history = concept.version_history
        for key, value in target.items():
            if key in ("version_history", "version"):
                continue
            setattr(concept, key, copy.deepcopy(value))
        concept.version_history = history
        self.record_version(
            concept_name,
            "restore",
            f"restored version {version} by {author}",
            author,
            previous_snapshot=prior,
        )
        return concept

    def promote(self, concept_name: str, author: str = "system") -> None:
        """Promote a concept to active status (Section 6.2 source semantics)."""
        concept = self.concepts.get(concept_name)
        if concept is None:
            return
        prior = concept_snapshot(concept)
        concept.status = "active"
        self.record_version(
            concept_name,
            "promote",
            f"promoted to active by {author}",
            author,
            previous_snapshot=prior,
        )

    def demote(self, concept_name: str, author: str = "system") -> None:
        """Return a promoted concept to provisional status and record it."""
        concept = self.concepts.get(concept_name)
        if concept is None:
            return
        prior = concept_snapshot(concept)
        concept.status = "provisional"
        self.record_version(
            concept_name,
            "demote",
            f"demoted to provisional by {author}",
            author,
            previous_snapshot=prior,
        )

    def retire(self, concept_name: str, author: str = "system") -> None:
        """Retire a concept (Section 6.2 source semantics)."""
        concept = self.concepts.get(concept_name)
        if concept is None:
            return
        prior = concept_snapshot(concept)
        concept.status = "retired"
        self.record_version(
            concept_name,
            "retire",
            f"retired by {author}",
            author,
            previous_snapshot=prior,
        )

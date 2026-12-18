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
"""Block 5: Autonomous learning loop (Section 9.7, Phase 11).

The learner mines the episode corpus with classical counting and grouping:
feature tuples are ``(concept_set, relation_pattern, action_schema_sequence,
outcome)``.  Groups must meet the support threshold and differ from the
baseline success rate by at least 0.2.  Candidate patterns are validated on
a chronological 80/20 split (precision, recall, support) and promoted to
provisional concepts or warning constraints.  Failure-correlated patterns
become hazards/warnings, never object classes.

No gradients, neural networks, embeddings, or LLMs are used.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from core.memory import Episode, signature_distance

# Universal hardening bounds.
MAX_PATTERNS = 10000
MAX_REJECTED_HYPOTHESES = 10000
MAX_EPISODES_MINED = 100000
MAX_SUPPORTING_EPISODES = 100000
MAX_VALIDATION_EPISODES = 100000
MAX_PROMOTED_CONCEPTS = 10000
MAX_LEARNER_RULES = 4096


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in sorted(value.items(), key=lambda p: str(p[0]))}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_json_safe(v) for v in value), key=lambda v: json.dumps(v, sort_keys=True, default=str))
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _hypothesis_hash(defining_tuple: Any) -> str:
    encoded = json.dumps(
        _json_safe(defining_tuple), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _ep_get(episode: Any, key: str, default: Any = None) -> Any:
    if isinstance(episode, dict):
        return episode.get(key, default)
    return getattr(episode, key, default)


def _ep_id(episode: Any) -> str:
    return str(_ep_get(episode, "id", _ep_get(episode, "episode_id", "")))


def _ep_outcome(episode: Any) -> str:
    return str(_ep_get(episode, "outcome", "no_op") or "no_op")


def _episode_concepts(episode: Any) -> tuple[str, ...]:
    concepts: set[str] = set()
    versions = _ep_get(episode, "concept_versions", {}) or {}
    if isinstance(versions, dict):
        concepts.update(str(name) for name in versions if name)
    elif isinstance(versions, (list, tuple, set)):
        concepts.update(str(name) for name in versions if name)
    snapshots = _ep_get(episode, "object_snapshot", []) or []
    for item in snapshots:
        if not isinstance(item, dict):
            continue
        name = item.get("class_name") or item.get("concept") or item.get("name")
        if name and str(name).upper() not in ("UNKNOWN", "NONE"):
            concepts.add(str(name))
    for item in _ep_get(episode, "thought_chain", []) or []:
        if not isinstance(item, dict):
            continue
        if item.get("concept") or item.get("concept_name"):
            concepts.add(str(item.get("concept") or item.get("concept_name")))
        if isinstance(item.get("concepts"), (list, tuple, set)):
            concepts.update(str(c) for c in item["concepts"] if c)
    return tuple(sorted(concepts))


def _episode_relation_pattern(episode: Any) -> str:
    explicit = _ep_get(episode, "relation_pattern", None)
    if explicit:
        return str(explicit)
    relations: list[str] = []
    for item in _ep_get(episode, "thought_chain", []) or []:
        if not isinstance(item, dict):
            continue
        if item.get("relation_pattern"):
            relations.append(str(item["relation_pattern"]))
        rel = item.get("relation")
        if rel:
            relations.append(str(rel))
        if item.get("type") in ("relation", "relations") or item.get("kind") == "relation":
            payload = {
                key: item[key]
                for key in sorted(item)
                if key not in ("timestamp", "world_id")
            }
            relations.append(json.dumps(_json_safe(payload), sort_keys=True))
        rels = item.get("relations")
        if isinstance(rels, dict):
            for key in sorted(rels):
                relations.append(f"{key}:{_json_safe(rels[key])}")
    metadata = _ep_get(episode, "metadata", {}) or {}
    if isinstance(metadata, dict) and metadata.get("relation_pattern"):
        relations.append(str(metadata["relation_pattern"]))
    return "|".join(sorted(set(relations)))


def _episode_action_sequence(episode: Any) -> tuple[str, ...]:
    actions: list[str] = []
    for action in _ep_get(episode, "self_actions", []) or []:
        if isinstance(action, dict):
            value = action.get("action") or action.get("schema") or action.get("action_id")
            if value:
                actions.append(str(value))
    if not actions:
        for item in _ep_get(episode, "thought_chain", []) or []:
            if not isinstance(item, dict):
                continue
            if item.get("kind") == "candidate_evaluation":
                if item.get("feasible") and item.get("action_id") and not actions:
                    actions.append(str(item["action_id"]))
            value = item.get("action") or item.get("schema")
            if value and (item.get("self") or item.get("kind") == "action"):
                actions.append(str(value))
    return tuple(actions)


def _episode_feature_tuple(episode: Any) -> tuple[tuple[str, ...], str, tuple[str, ...], str]:
    return (
        _episode_concepts(episode),
        _episode_relation_pattern(episode),
        _episode_action_sequence(episode),
        _ep_outcome(episode),
    )


def _episode_signature(episode: Any) -> dict[str, list[float]] | None:
    direct = _ep_get(episode, "signature", None)
    if isinstance(direct, dict):
        converted = {
            str(channel): [float(x) for x in vector]
            for channel, vector in direct.items()
            if isinstance(vector, (list, tuple))
        }
        if converted:
            return converted
    metadata = _ep_get(episode, "metadata", {}) or {}
    if isinstance(metadata, dict):
        value = metadata.get("signature")
        if isinstance(value, dict):
            converted = {
                str(channel): [float(x) for x in vector]
                for channel, vector in value.items()
                if isinstance(vector, (list, tuple))
            }
            if converted:
                return converted
    snapshots = _ep_get(episode, "object_snapshot", []) or []
    for item in snapshots:
        if not isinstance(item, dict):
            continue
        if item.get("self") or item.get("agent_id") in ("ego", "self"):
            sig = item.get("signature")
            if isinstance(sig, dict):
                converted = {
                    str(channel): [float(x) for x in vector]
                    for channel, vector in sig.items()
                    if isinstance(vector, (list, tuple))
                }
                if converted:
                    return converted
    return None


def medoid_signature(
    members: list[tuple[str, dict[str, list[float]] | None]],
) -> tuple[str | None, dict[str, list[float]] | None]:
    """Return the ``(episode_id, signature)`` medoid (Section 9.7 step 5).

    Sums :func:`signature_distance` to all other members and picks the
    minimum sum.  Ties break by episode id, never randomly.
    """
    valid = [(eid, sig) for eid, sig in members if sig]
    if not valid:
        return None, None
    best_id: str | None = None
    best_sig: dict[str, list[float]] | None = None
    best_sum: float | None = None
    for eid, sig in sorted(valid, key=lambda pair: pair[0]):
        total = 0.0
        for other_id, other_sig in valid:
            if other_id == eid:
                continue
            total += signature_distance(sig, other_sig)
        if best_sum is None or total < best_sum - 1e-12:
            best_sum = total
            best_id = eid
            best_sig = sig
    return best_id, best_sig


@dataclass
class Pattern:
    id: str
    description: str
    pattern_key: str
    supporting_episodes: list[str] = field(default_factory=list)
    contradicting_episodes: list[str] = field(default_factory=list)
    precision: float = 0.0
    recall: float = 0.0
    support: int = 0
    status: str = "candidate"  # candidate | validated | promoted | rejected
    created_at: float = 0.0
    validated_at: float | None = None
    rejection_reason: str | None = None
    # Mined hypothesis metadata.
    defining_tuple: Any = None
    hypothesis_hash: str = ""
    defining_features: list[Any] | None = None
    is_hazard: bool = False
    warning: str = ""
    medoid_episode_id: str | None = None
    signature_template: dict[str, list[float]] | None = None
    relation_pattern: str = ""
    action_sequence: list[str] = field(default_factory=list)
    support_at_rejection: int = 0
    promoted_to: str | None = None


@dataclass
class LearningResult:
    pattern_id: str
    pattern_key: str
    status: str
    precision: float
    recall: float
    support: int
    trace: dict[str, Any] = field(default_factory=dict)


class AutonomousLearner:
    """Autonomous learning loop over the episode corpus.

    Phase 11 of Section 22. Can be developed in parallel after Phase 7 but
    activates only when the episode corpus is large enough (100 episodes).
    """

    def __init__(
        self,
        min_episodes: int = 100,
        min_precision: float = 0.7,
        min_recall: float = 0.6,
        min_support: int = 10,
        baseline_gap: float = 0.2,
        validation_fraction: float = 0.2,
    ) -> None:
        self.min_episodes = min_episodes
        self.min_precision = min_precision
        self.min_recall = min_recall
        self.min_support = min_support
        self.baseline_gap = baseline_gap
        self.validation_fraction = validation_fraction
        self.patterns: dict[str, Pattern] = {}
        self.rejected_hypotheses: list[dict[str, Any]] = []
        self._pattern_counter = 0
        self.last_trace: dict[str, Any] = {}
        # Hardening diagnostics.
        self._mined_episode_count = 0
        self._promoted_count = 0

    # ------------------------------------------------------------------
    # Seeding / validation / promotion API
    # ------------------------------------------------------------------

    def seed_pattern(
        self,
        pattern_key: str,
        description: str,
        supporting_episode_ids: list[str],
        contradicting_episode_ids: list[str] | None = None,
        defining_tuple: Any = None,
        is_hazard: bool = False,
    ) -> Pattern:
        """Seed a pattern from episodes (Section 22, Phase 11)."""
        # Hardening: cap total patterns.
        if len(self.patterns) >= MAX_PATTERNS:
            raise ValueError(f"pattern limit {MAX_PATTERNS} reached")
        self._pattern_counter += 1
        supporting = list(supporting_episode_ids)
        contradicting = list(contradicting_episode_ids or [])
        # Hardening: cap supporting/contradicting lists.
        if len(supporting) > MAX_SUPPORTING_EPISODES:
            supporting = supporting[:MAX_SUPPORTING_EPISODES]
        if len(contradicting) > MAX_SUPPORTING_EPISODES:
            contradicting = contradicting[:MAX_SUPPORTING_EPISODES]

        total = len(supporting) + len(contradicting)
        precision = len(supporting) / total if total > 0 else 0.0
        recall = len(supporting) / max(len(supporting), 1)
        support = len(supporting)
        key_tuple = (
            defining_tuple
            if defining_tuple is not None
            else {"pattern_key": pattern_key, "kind": pattern_key.split(":", 1)[0]}
        )

        pattern = Pattern(
            id=f"pattern_{self._pattern_counter:04d}",
            description=description,
            pattern_key=pattern_key,
            supporting_episodes=supporting,
            contradicting_episodes=contradicting,
            precision=precision,
            recall=recall,
            support=support,
            status="candidate",
            created_at=time.time(),
            defining_tuple=key_tuple,
            hypothesis_hash=_hypothesis_hash(key_tuple),
            is_hazard=bool(is_hazard),
        )
        self.patterns[pattern.id] = pattern
        return pattern

    def _pattern_matches_episode(self, pattern: Pattern, episode: Any) -> bool:
        episode_key = _ep_get(episode, "pattern_key", None)
        if episode_key is not None:
            return str(episode_key) == pattern.pattern_key
        if pattern.defining_features is not None:
            features = _episode_feature_tuple(episode)
            normalized = [list(features[0]), features[1], list(features[2])]
            expected = [
                list(pattern.defining_features[0]),
                pattern.defining_features[1],
                list(pattern.defining_features[2]),
            ]
            return normalized == expected
        return False

    def validate_pattern(
        self,
        pattern_id: str,
        validation_episodes: list[dict[str, Any]],
        raise_on_insufficient: bool = False,
    ) -> LearningResult:
        """Validate a pattern on a chronological validation split.

        A pattern is validated if precision >= min_precision, recall >=
        min_recall, and support >= min_support.  Otherwise it is rejected
        and stored in rejected_hypotheses with a hash of its defining tuple.
        """
        pattern = self.patterns.get(pattern_id)
        if pattern is None:
            raise ValueError(f"unknown pattern: {pattern_id}")

        now = time.time()
        validation_len = len(validation_episodes)
        if validation_len < self.min_support:
            # Do not lower the support threshold just because the split is
            # small; wait until enough validation episodes arrive.
            if raise_on_insufficient:
                raise ValueError(
                    f"validation split has {validation_len} episodes; "
                    f"need at least {self.min_support}"
                )
            trace = {
                "pattern_id": pattern.id,
                "pattern_key": pattern.pattern_key,
                "hypothesis_hash": pattern.hypothesis_hash,
                "validation_episodes": validation_len,
                "status": "waiting",
                "reason": (
                    f"validation split has {validation_len} episodes; "
                    f"need at least {self.min_support}"
                ),
            }
            return LearningResult(
                pattern_id=pattern.id,
                pattern_key=pattern.pattern_key,
                status=pattern.status,
                precision=pattern.precision,
                recall=pattern.recall,
                support=pattern.support,
                trace=trace,
            )

        supporting = 0
        contradicting = 0
        matching_ids: list[str] = []
        for episode in validation_episodes:
            if self._pattern_matches_episode(pattern, episode):
                matching_ids.append(_ep_id(episode))
                if pattern.is_hazard:
                    # For a hazard hypothesis, a failure is support and a
                    # success is a contradiction.
                    if _ep_outcome(episode) == "success":
                        contradicting += 1
                    else:
                        supporting += 1
                else:
                    if _ep_outcome(episode) == "success":
                        supporting += 1
                    else:
                        contradicting += 1

        total = supporting + contradicting
        precision = supporting / total if total > 0 else 0.0
        recall = supporting / max(total, 1)
        support = supporting

        pattern.precision = precision
        pattern.recall = recall
        pattern.support = support
        pattern.validated_at = now

        trace: dict[str, Any] = {
            "pattern_id": pattern.id,
            "pattern_key": pattern.pattern_key,
            "hypothesis_hash": pattern.hypothesis_hash,
            "is_hazard": pattern.is_hazard,
            "validation_episodes": validation_len,
            "matching_episodes": len(matching_ids),
            "supporting": supporting,
            "contradicting": contradicting,
            "precision": precision,
            "recall": recall,
            "support": support,
        }

        if (
            precision >= self.min_precision
            and recall >= self.min_recall
            and support >= self.min_support
        ):
            pattern.status = "validated"
            pattern.rejection_reason = None
            trace["status"] = "validated"
            trace["reason"] = (
                f"precision={precision:.2f} >= {self.min_precision}, "
                f"recall={recall:.2f} >= {self.min_recall}, "
                f"support={support} >= {self.min_support}"
            )
        else:
            pattern.status = "rejected"
            trace["status"] = "rejected"
            reasons = []
            if precision < self.min_precision:
                reasons.append(f"precision={precision:.2f} < {self.min_precision}")
            if recall < self.min_recall:
                reasons.append(f"recall={recall:.2f} < {self.min_recall}")
            if support < self.min_support:
                reasons.append(f"support={support} < {self.min_support}")
            reason_text = "; ".join(reasons)
            pattern.rejection_reason = reason_text
            pattern.support_at_rejection = max(pattern.support_at_rejection, support)
            trace["reason"] = reason_text

            rejection = {
                "pattern_id": pattern.id,
                "pattern_key": pattern.pattern_key,
                "description": pattern.description,
                "reason": reason_text,
                "precision": precision,
                "recall": recall,
                "support": support,
                "support_at_rejection": pattern.support_at_rejection,
                "hypothesis_hash": pattern.hypothesis_hash,
                "defining_tuple": _json_safe(pattern.defining_tuple),
                "is_hazard": pattern.is_hazard,
                "rejected_at": now,
            }
            existing = next(
                (
                    item
                    for item in self.rejected_hypotheses
                    if item.get("hypothesis_hash") == pattern.hypothesis_hash
                ),
                None,
            )
            if existing is None:
                # Hardening: cap rejected hypotheses.
                if len(self.rejected_hypotheses) >= MAX_REJECTED_HYPOTHESES:
                    # Drop oldest rejection to make room.
                    self.rejected_hypotheses.pop(0)
                self.rejected_hypotheses.append(rejection)
            else:
                existing.update(rejection)

        self.last_trace = trace
        return LearningResult(
            pattern_id=pattern.id,
            pattern_key=pattern.pattern_key,
            status=pattern.status,
            precision=precision,
            recall=recall,
            support=support,
            trace=trace,
        )

    def should_retry(self, hypothesis_hash: str, current_support: int) -> bool:
        """A rejected hypothesis is retried only if support grew by >= 50%."""
        for item in self.rejected_hypotheses:
            if item.get("hypothesis_hash") == hypothesis_hash:
                rejected_support = max(
                    1, int(item.get("support_at_rejection", item.get("support", 0)) or 0)
                )
                return current_support >= rejected_support * 1.5
        return True

    def promote_pattern(
        self,
        pattern_id: str,
        book: Any = None,
        memory: Any = None,
        hazard_constraints: list[Any] | None = None,
        domain_profile: Any = None,
    ) -> Any:
        """Promote a validated pattern with a trace.

        Success patterns become provisional autonomously induced concepts
        when an ObjectBook is supplied.  Failure-correlated patterns become
        learned soft warning/hazard constraints, never object classes.
        Returns the promoted concept/constraint, or None when no target store
        was provided.
        """
        pattern = self.patterns.get(pattern_id)
        if pattern is None:
            raise ValueError(f"unknown pattern: {pattern_id}")
        if pattern.status != "validated":
            raise ValueError(f"pattern {pattern_id} is not validated")

        now = time.time()
        target: Any = None
        if pattern.is_hazard:
            if hazard_constraints is not None:
                from core.constraint import Constraint

                constraint = Constraint(
                    id=f"learned_warning_{pattern.id}",
                    category="hazard",
                    scope="action",
                    weight=1.0,
                    hard=False,
                    source="learned",
                    description=pattern.warning or pattern.description,
                )
                hazard_constraints.append(constraint)
                target = constraint
                pattern.promoted_to = constraint.id
        else:
            if book is not None:
                from core.book import Concept

                base_name = re.sub(r"[^A-Za-z0-9_]+", "_", pattern.pattern_key).strip("_")
                name = f"learned_{pattern.id}" + (f"_{base_name[:32]}" if base_name else "")
                concept = Concept(
                    name=name,
                    version=1,
                    status="provisional",
                    source="autonomously_induced",
                    class_type="object",
                    signature_templates=(
                        {k: list(v) for k, v in pattern.signature_template.items()}
                        if pattern.signature_template
                        else {}
                    ),
                    signature_valid=(
                        {k: True for k in pattern.signature_template}
                        if pattern.signature_template
                        else {}
                    ),
                    properties={
                        "pattern_key": pattern.pattern_key,
                        "relation_pattern": pattern.relation_pattern,
                        "action_sequence": list(pattern.action_sequence),
                        "is_hazard": False,
                    },
                    allowed_actions=list(pattern.action_sequence),
                    human_rule=None,
                    recognizer_spec=(
                        {
                            "op": "relation_pattern",
                            "relation_pattern": pattern.relation_pattern,
                            "action_sequence": list(pattern.action_sequence),
                        }
                        if pattern.relation_pattern and not pattern.signature_template
                        else None
                    ),
                    created_at=pattern.created_at,
                    updated_at=now,
                    validation_stats={
                        "precision": pattern.precision,
                        "recall": pattern.recall,
                        "support": pattern.support,
                        "last_validated": pattern.validated_at or now,
                        "revalidation_cycles": 0,
                        "consecutive_low_precision": 0,
                    },
                )
                book.add(concept)
                target = concept
                pattern.promoted_to = concept.name
                if memory is not None:
                    episode = Episode(
                        id=f"promote_{pattern.id}",
                        timestamp=now,
                        domain=str(getattr(domain_profile, "name", "") or ""),
                        mode="learning",
                        context_tags=[f"promoted:{concept.name}"],
                        outcome="success",
                        thought_chain=[
                            {
                                "kind": "autonomous_promotion",
                                "pattern_id": pattern.id,
                                "hypothesis_hash": pattern.hypothesis_hash,
                                "concept_name": concept.name,
                                "precision": pattern.precision,
                                "recall": pattern.recall,
                                "support": pattern.support,
                            }
                        ],
                    )
                    memory.add_episode(episode)

        pattern.status = "promoted"
        self.last_trace = {
            "pattern_id": pattern.id,
            "pattern_key": pattern.pattern_key,
            "hypothesis_hash": pattern.hypothesis_hash,
            "status": "promoted",
            "kind": "hazard_constraint" if pattern.is_hazard else "concept",
            "promoted_to": pattern.promoted_to,
            "precision": pattern.precision,
            "recall": pattern.recall,
            "support": pattern.support,
            "timestamp": now,
        }
        return target

    # ------------------------------------------------------------------
    # Autonomous mining over episodes (Section 9.7)
    # ------------------------------------------------------------------

    def _record_rejection_skip(self, defining_tuple: Any, support: int) -> bool:
        h = _hypothesis_hash(defining_tuple)
        return not self.should_retry(h, support)

    def learn(
        self,
        episodes: list[Any],
        book: Any = None,
        memory: Any = None,
        domain_profile: Any = None,
        hazard_constraints: list[Any] | None = None,
        auto_promote: bool = True,
    ) -> list[LearningResult]:
        """Mine, validate, and (optionally) promote patterns from episodes.

        Returns one :class:`LearningResult` for each mined hypothesis.
        """
        # Hardening: cap episodes mined per call.
        if len(episodes) > MAX_EPISODES_MINED:
            episodes = episodes[:MAX_EPISODES_MINED]
        ordered = sorted(
            list(episodes),
            key=lambda ep: (
                float(_ep_get(ep, "timestamp", 0.0) or 0.0),
                _ep_id(ep),
            ),
        )
        self._mined_episode_count += len(ordered)
        result_trace: dict[str, Any] = {
            "episodes": len(ordered),
            "min_episodes": self.min_episodes,
            "activated": False,
            "results": [],
        }
        if len(ordered) < self.min_episodes:
            result_trace["reason"] = (
                f"corpus has {len(ordered)} episodes; need {self.min_episodes}"
            )
            self.last_trace = result_trace
            return []

        split_index = max(
            0, int(len(ordered) * (1.0 - self.validation_fraction))
        )
        train = ordered[:split_index]
        validation = ordered[split_index:]
        result_trace["activated"] = True
        result_trace["train_episodes"] = len(train)
        result_trace["validation_episodes"] = len(validation)

        # Build feature tuples and baseline success rate on the mining split.
        features = []
        success_count = 0
        for episode in train:
            feature = _episode_feature_tuple(episode)
            features.append((episode, feature))
            if feature[3] == "success":
                success_count += 1
        baseline = success_count / len(train) if train else 0.0
        result_trace["baseline_success_rate"] = baseline

        groups: dict[tuple, list[Any]] = {}
        for episode, feature in features:
            groups.setdefault(feature[:3], []).append((episode, feature[3]))

        outcomes: list[LearningResult] = []
        groups_iterated = 0
        for defining in sorted(groups, key=lambda item: json.dumps(_json_safe(item), sort_keys=True)):
            # Hardening: cap groups iterated per learn call.
            if groups_iterated >= MAX_LEARNER_RULES:
                result_trace.setdefault("groups_truncated", True)
                break
            groups_iterated += 1
            members = groups[defining]
            group_support = len(members)
            if group_support < self.min_support:
                continue
            successes = [ep for ep, outcome in members if outcome == "success"]
            failures = [ep for ep, outcome in members if outcome != "success"]
            success_rate = len(successes) / group_support
            gap = success_rate - baseline
            if abs(gap) < self.baseline_gap - 1e-12:
                continue

            is_hazard = gap <= -self.baseline_gap + 1e-12
            supporting = failures if is_hazard else successes
            contradicting = successes if is_hazard else failures
            if len(supporting) < self.min_support:
                continue

            hypothesis_tuple = {
                "defining_features": _json_safe(list(defining)),
                "is_hazard": bool(is_hazard),
            }
            hypothesis_hash = _hypothesis_hash(hypothesis_tuple)
            if not self.should_retry(hypothesis_hash, len(supporting)):
                result_trace.setdefault("skipped_rejected", []).append(hypothesis_hash)
                continue

            concepts, relation_pattern, actions = defining
            description = (
                f"{'hazard' if is_hazard else 'success'} pattern: "
                f"concepts={list(concepts)}, relations={relation_pattern!r}, "
                f"actions={list(actions)}"
            )
            pattern_key = f"{'hazard' if is_hazard else 'pattern'}:{hypothesis_hash}"
            pattern = self.seed_pattern(
                pattern_key=pattern_key,
                description=description,
                supporting_episode_ids=[_ep_id(ep) for ep in supporting],
                contradicting_episode_ids=[_ep_id(ep) for ep in contradicting],
                defining_tuple=hypothesis_tuple,
                is_hazard=is_hazard,
            )
            pattern.defining_features = [list(concepts), relation_pattern, list(actions)]
            pattern.relation_pattern = relation_pattern
            pattern.action_sequence = list(actions)
            pattern.support_at_rejection = len(supporting)

            if not is_hazard:
                medoid_id, medoid = medoid_signature(
                    [(_ep_id(ep), _episode_signature(ep)) for ep in supporting]
                )
                pattern.medoid_episode_id = medoid_id
                pattern.signature_template = medoid

            if is_hazard:
                pattern.warning = (
                    f"pattern {pattern_key} correlated with non-success outcomes "
                    f"(support={len(supporting)}, success_rate={success_rate:.2f}, "
                    f"baseline={baseline:.2f})"
                )

            result = self.validate_pattern(pattern.id, validation)
            if result.status == "validated" and auto_promote:
                # Hardening: cap promoted concepts.
                if self._promoted_count >= MAX_PROMOTED_CONCEPTS:
                    result.trace["promotion_skipped"] = "promotion limit reached"
                else:
                    promoted = self.promote_pattern(
                        pattern.id,
                        book=book,
                        memory=memory,
                        hazard_constraints=hazard_constraints,
                        domain_profile=domain_profile,
                    )
                    result.status = "promoted"
                    result.trace["status"] = "promoted"
                    result.trace["promoted_to"] = pattern.promoted_to
                    result.trace["promotion_kind"] = (
                        "hazard_constraint" if is_hazard else "concept"
                    )
                    result.trace["promoted_object"] = type(promoted).__name__ if promoted is not None else None
                    self._promoted_count += 1
            outcomes.append(result)
            result_trace["results"].append(dict(result.trace))

        self.last_trace = result_trace
        return outcomes

    # Backwards-friendly aliases for callers/tests.
    mine_episodes = learn
    run = learn

    # ------------------------------------------------------------------
    # Revalidation of learned concepts (Section 9.7)
    # ------------------------------------------------------------------

    def revalidate(
        self,
        book: Any,
        episodes: list[Any],
        now: float | None = None,
        min_precision: float = 0.6,
        retire_precision: float = 0.5,
    ) -> list[dict[str, Any]]:
        """Revalidate autonomously induced concepts.

        Precision < 0.6 demotes to ``disputed``; precision < 0.5 in two
        consecutive cycles retires the concept.  Returns a trace per concept.
        """
        now = time.time() if now is None else float(now)
        traces: list[dict[str, Any]] = []
        for name in sorted(getattr(book, "concepts", {}) or {}):
            concept = book.concepts[name]
            if getattr(concept, "source", "") != "autonomously_induced":
                continue
            if getattr(concept, "status", "") in ("retired",):
                continue
            stats = dict(getattr(concept, "validation_stats", {}) or {})
            relevant = []
            for episode in episodes:
                concepts = _episode_concepts(episode)
                if name in concepts:
                    relevant.append(episode)
            if relevant:
                successes = sum(1 for ep in relevant if _ep_outcome(ep) == "success")
                precision = successes / len(relevant)
                support = successes
            else:
                precision = float(stats.get("precision", 0.0) or 0.0)
                support = int(stats.get("support", 0) or 0)
            recall = float(stats.get("recall", precision))
            stats["precision"] = precision
            stats["recall"] = recall
            stats["support"] = support
            stats["last_validated"] = now
            cycles = int(stats.get("revalidation_cycles", 0) or 0) + 1
            stats["revalidation_cycles"] = cycles
            action = "keep"
            if precision < retire_precision:
                consecutive = int(stats.get("consecutive_low_precision", 0) or 0) + 1
                stats["consecutive_low_precision"] = consecutive
                if consecutive >= 2:
                    book.retire(name, author="autonomous")
                    action = "retire"
                else:
                    concept.status = "disputed"
                    action = "dubious"
            elif precision < min_precision:
                stats["consecutive_low_precision"] = 0
                concept.status = "disputed"
                action = "dispute"
            else:
                stats["consecutive_low_precision"] = 0
                action = "keep"
            concept.validation_stats = stats
            traces.append(
                {
                    "concept": name,
                    "precision": precision,
                    "recall": recall,
                    "support": support,
                    "cycles": cycles,
                    "action": action,
                    "status": concept.status,
                }
            )
        self.last_trace = {"revalidation": traces, "timestamp": now}
        return traces

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def ready_patterns(self) -> list[Pattern]:
        """Return patterns with enough episodes to be candidates for seeding."""
        return [
            p for p in self.patterns.values()
            if p.support >= self.min_support and p.status == "candidate"
        ]

    def corpus_size(self) -> int:
        """Total number of episodes seen by the learner via seeded patterns."""
        return sum(
            len(p.supporting_episodes) + len(p.contradicting_episodes)
            for p in self.patterns.values()
        )

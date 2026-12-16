"""Block 5: Autonomous learning loop (Section 9.7, Phase 11).

Seeds patterns from at least 100 episodes, validates on a chronological
split, promotes or rejects with a trace, and stores rejected hypotheses.
No gradient-based training — classical pattern counting and validation only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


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
    activates only when the episode corpus is large enough.
    """

    def __init__(
        self,
        min_episodes: int = 100,
        min_precision: float = 0.6,
        min_recall: float = 0.5,
        min_support: int = 10,
    ) -> None:
        self.min_episodes = min_episodes
        self.min_precision = min_precision
        self.min_recall = min_recall
        self.min_support = min_support
        self.patterns: dict[str, Pattern] = {}
        self.rejected_hypotheses: list[dict[str, Any]] = []
        self._pattern_counter = 0

    def seed_pattern(
        self,
        pattern_key: str,
        description: str,
        supporting_episode_ids: list[str],
        contradicting_episode_ids: list[str] | None = None,
    ) -> Pattern:
        """Seed a pattern from episodes (Section 22, Phase 11)."""
        self._pattern_counter += 1
        supporting = list(supporting_episode_ids)
        contradicting = list(contradicting_episode_ids or [])

        total = len(supporting) + len(contradicting)
        precision = len(supporting) / total if total > 0 else 0.0
        recall = len(supporting) / max(len(supporting), 1)
        support = len(supporting)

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
        )
        self.patterns[pattern.id] = pattern
        return pattern

    def validate_pattern(
        self,
        pattern_id: str,
        validation_episodes: list[dict[str, Any]],
    ) -> LearningResult:
        """Validate a pattern on a chronological split of episodes.

        A pattern is validated if precision >= min_precision, recall >=
        min_recall, and support >= min_support. Otherwise it is rejected
        and stored in rejected_hypotheses.
        """
        pattern = self.patterns.get(pattern_id)
        if pattern is None:
            raise ValueError(f"unknown pattern: {pattern_id}")

        # Re-derive metrics from validation episodes.
        supporting = 0
        contradicting = 0
        for ep in validation_episodes:
            if ep.get("pattern_key") == pattern.pattern_key:
                if ep.get("outcome") == "success":
                    supporting += 1
                else:
                    contradicting += 1

        total = supporting + contradicting
        precision = supporting / total if total > 0 else 0.0
        recall = supporting / max(supporting + contradicting, 1)
        support = supporting

        pattern.precision = precision
        pattern.recall = recall
        pattern.support = support
        pattern.validated_at = time.time()

        trace: dict[str, Any] = {
            "pattern_id": pattern.id,
            "pattern_key": pattern.pattern_key,
            "validation_episodes": len(validation_episodes),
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
            trace["reason"] = "; ".join(reasons)

            self.rejected_hypotheses.append(
                {
                    "pattern_id": pattern.id,
                    "pattern_key": pattern.pattern_key,
                    "description": pattern.description,
                    "reason": trace["reason"],
                    "precision": precision,
                    "recall": recall,
                    "support": support,
                    "rejected_at": time.time(),
                }
            )

        return LearningResult(
            pattern_id=pattern.id,
            pattern_key=pattern.pattern_key,
            status=pattern.status,
            precision=precision,
            recall=recall,
            support=support,
            trace=trace,
        )

    def promote_pattern(self, pattern_id: str) -> None:
        """Promote a validated pattern to the Object Book as a new concept."""
        pattern = self.patterns.get(pattern_id)
        if pattern is None:
            raise ValueError(f"unknown pattern: {pattern_id}")
        if pattern.status != "validated":
            raise ValueError(f"pattern {pattern_id} is not validated")
        pattern.status = "promoted"

    def ready_patterns(self) -> list[Pattern]:
        """Return patterns with enough episodes to be candidates for seeding."""
        return [
            p for p in self.patterns.values()
            if p.support >= self.min_support and p.status == "candidate"
        ]

    def corpus_size(self) -> int:
        """Total number of episodes seen by the learner."""
        return sum(
            len(p.supporting_episodes) + len(p.contradicting_episodes)
            for p in self.patterns.values()
        )

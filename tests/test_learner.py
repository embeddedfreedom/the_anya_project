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
"""Phase 11 Autonomous Learner tests (Section 9.7)."""

import unittest

from core.learner import AutonomousLearner, Pattern


class LearnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.learner = AutonomousLearner(
            min_episodes=100,
            min_precision=0.6,
            min_recall=0.5,
            min_support=10,
        )

    def test_seed_pattern(self) -> None:
        supporting = [f"ep_{i}" for i in range(20)]
        contradicting = [f"ep_{i}" for i in range(5)]
        pattern = self.learner.seed_pattern(
            pattern_key="knight_fork",
            description="Knight fork pattern",
            supporting_episode_ids=supporting,
            contradicting_episode_ids=contradicting,
        )
        self.assertEqual(pattern.pattern_key, "knight_fork")
        self.assertEqual(pattern.status, "candidate")
        self.assertEqual(len(pattern.supporting_episodes), 20)
        self.assertEqual(len(pattern.contradicting_episodes), 5)
        self.assertAlmostEqual(pattern.precision, 20 / 25)
        self.assertEqual(pattern.support, 20)

    def test_validate_pattern_promotes(self) -> None:
        pattern = self.learner.seed_pattern(
            pattern_key="test_pattern",
            description="test",
            supporting_episode_ids=[f"e{i}" for i in range(15)],
            contradicting_episode_ids=[f"e{i}" for i in range(5)],
        )

        validation_episodes = [
            {"pattern_key": "test_pattern", "outcome": "success"}
            for _ in range(12)
        ] + [
            {"pattern_key": "test_pattern", "outcome": "failure"}
            for _ in range(3)
        ]

        result = self.learner.validate_pattern(pattern.id, validation_episodes)
        self.assertEqual(result.status, "validated")
        self.assertGreaterEqual(result.precision, 0.6)
        self.assertGreaterEqual(result.recall, 0.5)
        self.assertGreaterEqual(result.support, 10)

    def test_validate_pattern_rejects_low_precision(self) -> None:
        pattern = self.learner.seed_pattern(
            pattern_key="bad_pattern",
            description="bad",
            supporting_episode_ids=[f"e{i}" for i in range(15)],
            contradicting_episode_ids=[f"e{i}" for i in range(15)],
        )

        validation_episodes = [
            {"pattern_key": "bad_pattern", "outcome": "success"}
            for _ in range(5)
        ] + [
            {"pattern_key": "bad_pattern", "outcome": "failure"}
            for _ in range(15)
        ]

        result = self.learner.validate_pattern(pattern.id, validation_episodes)
        self.assertEqual(result.status, "rejected")
        self.assertLess(result.precision, 0.6)

    def test_rejected_hypotheses_stored(self) -> None:
        pattern = self.learner.seed_pattern(
            pattern_key="rejected_pattern",
            description="rejected",
            supporting_episode_ids=[f"e{i}" for i in range(10)],
            contradicting_episode_ids=[f"e{i}" for i in range(10)],
        )

        validation_episodes = [
            {"pattern_key": "rejected_pattern", "outcome": "failure"}
            for _ in range(20)
        ]

        self.learner.validate_pattern(pattern.id, validation_episodes)
        self.assertEqual(len(self.learner.rejected_hypotheses), 1)
        self.assertEqual(
            self.learner.rejected_hypotheses[0]["pattern_id"], pattern.id
        )

    def test_min_episodes_threshold(self) -> None:
        # With fewer than min_episodes, no patterns should be auto-seeded.
        # The learner waits until corpus is large enough (Section 22, Phase 11).
        self.assertEqual(self.learner.corpus_size(), 0)

    def test_promote_pattern(self) -> None:
        pattern = self.learner.seed_pattern(
            pattern_key="promotable",
            description="promotable",
            supporting_episode_ids=[f"e{i}" for i in range(20)],
            contradicting_episode_ids=[f"e{i}" for i in range(5)],
        )
        validation_episodes = [
            {"pattern_key": "promotable", "outcome": "success"}
            for _ in range(15)
        ] + [
            {"pattern_key": "promotable", "outcome": "failure"}
            for _ in range(5)
        ]
        self.learner.validate_pattern(pattern.id, validation_episodes)
        self.learner.promote_pattern(pattern.id)
        self.assertEqual(self.learner.patterns[pattern.id].status, "promoted")


class LearnerMiningTests(unittest.TestCase):
    def _episode(
        self,
        eid: str,
        timestamp: float,
        outcome: str,
        concept: str = "shape_obj",
        signature: dict[str, list[float]] | None = None,
        relation: str = "rel",
        action: str = "move",
    ) -> dict:
        episode = {
            "id": eid,
            "timestamp": timestamp,
            "outcome": outcome,
            "concept_versions": {concept: 1},
            "thought_chain": [
                {"kind": "relation", "relation_pattern": relation},
            ],
            "self_actions": [{"action": action}],
        }
        if signature is not None:
            episode["signature"] = signature
        return episode

    def _mining_corpus(self) -> list[dict]:
        episodes = []
        # Train (first 80): 30 group episodes (25 success, 5 failure);
        # remaining 50 are unrelated failures -> baseline success 25/80.
        episodes.append(
            self._episode("outlier", 0.0, "success", signature={"shape": [9.0, 9.0]})
        )
        for i in range(24):
            episodes.append(
                self._episode(
                    f"train_s_{i}",
                    float(i + 1),
                    "success",
                    signature={"shape": [0.1 + 0.001 * i, 0.2]},
                )
            )
        for i in range(5):
            episodes.append(
                self._episode(
                    f"train_f_{i}",
                    float(30 + i),
                    "failure",
                    signature={"shape": [0.1, 0.2]},
                )
            )
        for i in range(50):
            episodes.append(
                self._episode(
                    f"other_{i}",
                    float(40 + i),
                    "failure",
                    concept="other_obj",
                    relation="other_rel",
                    action="stop",
                )
            )
        # Validation (last 20): 15 success, 5 failure for the mined group.
        for i in range(15):
            episodes.append(
                self._episode(f"val_s_{i}", float(100 + i), "success")
            )
        for i in range(5):
            episodes.append(
                self._episode(f"val_f_{i}", float(120 + i), "failure")
            )
        return episodes

    def test_full_mining_validation_and_promotion(self) -> None:
        from core.book import ObjectBook
        from core.memory import MemorySystem

        learner = AutonomousLearner(
            min_episodes=100,
            min_precision=0.7,
            min_recall=0.6,
            min_support=10,
            baseline_gap=0.2,
        )
        corpus = self._mining_corpus()
        book = ObjectBook()
        memory = MemorySystem()
        results = learner.learn(corpus, book=book, memory=memory)

        self.assertTrue(learner.last_trace["activated"])
        self.assertEqual(learner.last_trace["train_episodes"], 80)
        self.assertEqual(learner.last_trace["validation_episodes"], 20)
        self.assertTrue(results)
        promoted = [r for r in results if r.status == "promoted"]
        self.assertTrue(promoted)
        pattern = learner.patterns[promoted[0].pattern_id]
        self.assertFalse(pattern.is_hazard)
        self.assertNotEqual(pattern.medoid_episode_id, "outlier")
        self.assertIsNotNone(pattern.signature_template)
        medoid_episode = next(
            ep for ep in corpus if ep["id"] == pattern.medoid_episode_id
        )
        self.assertEqual(
            pattern.signature_template, medoid_episode["signature"]
        )
        self.assertIn(pattern.promoted_to, book.concepts)
        concept = book.concepts[pattern.promoted_to]
        self.assertEqual(concept.status, "provisional")
        self.assertEqual(concept.source, "autonomously_induced")
        self.assertEqual(concept.class_type, "object")
        self.assertTrue(
            any("autonomous_promotion" == item.get("kind")
                for ep in memory.episodes
                for item in ep.thought_chain)
        )

    def test_failure_pattern_becomes_hazard_constraint_not_concept(self) -> None:
        from core.book import ObjectBook

        episodes = []
        # Train: 30 hazard members (25 failure, 5 success); 50 unrelated
        # successes -> baseline success (50 + 5) / 80.
        for i in range(25):
            episodes.append(self._episode(f"h_f_{i}", float(i), "failure"))
        for i in range(5):
            episodes.append(self._episode(f"h_s_{i}", float(25 + i), "success"))
        for i in range(50):
            episodes.append(
                self._episode(
                    f"ok_{i}",
                    float(30 + i),
                    "success",
                    concept="other_obj",
                    relation="other_rel",
                )
            )
        # Validation: 15 failures, 5 successes for the hazard group.
        for i in range(15):
            episodes.append(self._episode(f"vh_f_{i}", float(100 + i), "failure"))
        for i in range(5):
            episodes.append(self._episode(f"vh_s_{i}", float(120 + i), "success"))

        learner = AutonomousLearner()
        book = ObjectBook()
        constraints: list = []
        results = learner.learn(
            episodes, book=book, hazard_constraints=constraints
        )
        promoted = [r for r in results if r.status == "promoted"]
        self.assertTrue(promoted)
        hazard = learner.patterns[promoted[0].pattern_id]
        self.assertTrue(hazard.is_hazard)
        self.assertEqual(book.concepts, {})
        self.assertEqual(len(constraints), 1)
        self.assertEqual(constraints[0].category, "hazard")
        self.assertFalse(constraints[0].hard)
        self.assertEqual(constraints[0].source, "learned")

    def test_rejected_hypothesis_retry_threshold(self) -> None:
        learner = AutonomousLearner(min_precision=0.6, min_recall=0.5)
        pattern = learner.seed_pattern(
            pattern_key="retry_me",
            description="retry",
            supporting_episode_ids=[f"e{i}" for i in range(10)],
        )
        validation = [
            {"pattern_key": "retry_me", "outcome": "success"} for _ in range(6)
        ] + [
            {"pattern_key": "retry_me", "outcome": "failure"} for _ in range(14)
        ]
        result = learner.validate_pattern(pattern.id, validation)
        self.assertEqual(result.status, "rejected")
        rejected = learner.rejected_hypotheses[0]
        hypothesis_hash = rejected["hypothesis_hash"]
        self.assertFalse(learner.should_retry(hypothesis_hash, 8))
        self.assertTrue(learner.should_retry(hypothesis_hash, 9))

    def test_validation_waits_for_enough_episodes(self) -> None:
        learner = AutonomousLearner(min_support=10)
        pattern = learner.seed_pattern(
            pattern_key="waiting",
            description="waiting",
            supporting_episode_ids=[f"e{i}" for i in range(10)],
        )
        # Default does not raise; returns trace status waiting.
        result = learner.validate_pattern(
            pattern.id,
            [{"pattern_key": "waiting", "outcome": "success"} for _ in range(3)],
        )
        self.assertIsNotNone(result)
        self.assertEqual(result.trace["status"], "waiting")

    def test_revalidation_disputes_then_retires(self) -> None:
        from core.book import Concept, ObjectBook

        book = ObjectBook()
        concept = Concept(
            name="induced",
            version=1,
            status="active",
            source="autonomously_induced",
            class_type="object",
        )
        book.add(concept)
        failures = [
            {
                "id": f"f{i}",
                "outcome": "failure",
                "concept_versions": {"induced": 1},
            }
            for i in range(5)
        ]
        learner = AutonomousLearner()
        first = learner.revalidate(book, failures, now=1.0)
        self.assertEqual(first[0]["action"], "dubious")
        self.assertEqual(book.concepts["induced"].status, "disputed")
        second = learner.revalidate(book, failures, now=2.0)
        self.assertEqual(second[0]["action"], "retire")
        self.assertEqual(book.concepts["induced"].status, "retired")


if __name__ == "__main__":
    unittest.main()

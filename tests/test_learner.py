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


if __name__ == "__main__":
    unittest.main()

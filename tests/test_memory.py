"""Phase 3 Memory system tests (Sections 9.1-9.4)."""

import math
import unittest

from core.memory import (
    ACTIVATION_DECAY,
    AgentModel,
    AssociativeIndex,
    Episode,
    MemorySystem,
    UnknownBucket,
    signature_distance,
)


class EpisodeTests(unittest.TestCase):
    def test_episode_defaults(self) -> None:
        ep = Episode(id="ep1", domain="chess", mode="normal", outcome="success")
        self.assertEqual(ep.id, "ep1")
        self.assertEqual(ep.schema_version, 1)
        self.assertEqual(ep.learning_weight, 1.0)
        self.assertEqual(ep.supersedes, None)


class AssociativeIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.index = AssociativeIndex()
        self.episodes = [
            Episode(
                id="ep1",
                domain="chess",
                mode="normal",
                outcome="success",
                context_tags=["center_control"],
                agent_observations=[
                    {"agent_id": "ego", "action": "move_piece", "outcome": "success"}
                ],
                timestamp=1.0,
            ),
            Episode(
                id="ep2",
                domain="chess",
                mode="normal",
                outcome="failure",
                context_tags=["protest_zone"],
                agent_observations=[
                    {"agent_id": "opponent", "action": "move_piece", "outcome": "failure"}
                ],
                timestamp=2.0,
            ),
            Episode(
                id="ep3",
                domain="scheduling",
                mode="recovery",
                outcome="fail_safe",
                context_tags=["center_control"],
                agent_observations=[
                    {"agent_id": "ego", "action": "move", "outcome": "fail_safe"}
                ],
                timestamp=3.0,
            ),
        ]
        self.index.rebuild(self.episodes)

    def test_direct_key_match(self) -> None:
        results = self.index.query([("mode", "normal")], top_k=5)
        self.assertEqual(len(results), 2)
        ids = [ep.id for ep, _, _ in results]
        self.assertIn("ep1", ids)
        self.assertIn("ep2", ids)

    def test_score_ordering(self) -> None:
        # ep1 and ep3 both have context:center_control, so querying that key
        # should return them both.
        results = self.index.query([("context", "center_control")], top_k=5)
        ids = [ep.id for ep, _, _ in results]
        self.assertIn("ep1", ids)
        self.assertIn("ep3", ids)
        self.assertNotIn("ep2", ids)

    def test_top_k_limit(self) -> None:
        results = self.index.query([("mode", "normal")], top_k=1)
        self.assertEqual(len(results), 1)

    def test_empty_query_returns_empty(self) -> None:
        results = self.index.query([], top_k=5)
        self.assertEqual(len(results), 0)


class AgentModelTests(unittest.TestCase):
    def test_observation_and_prediction(self) -> None:
        model = AgentModel(agent_id="ego", kind="ego")
        model.add_observation("state_A", "move_piece", "success")
        model.add_observation("state_A", "move_piece", "failure")
        model.add_observation("state_A", "pass", "success")
        prediction = model.predict("state_A")
        self.assertEqual(prediction, "move_piece")

    def test_unknown_state_returns_none(self) -> None:
        model = AgentModel(agent_id="opponent")
        self.assertIsNone(model.predict("never_seen"))

    def test_accuracy_update(self) -> None:
        model = AgentModel(agent_id="test")
        model.update_accuracy(3, 4)
        self.assertEqual(model.prediction_accuracy, 0.75)

    def test_strategy_shift(self) -> None:
        model = AgentModel(agent_id="opponent")
        model.record_strategy_shift("sicilian", "french", "ep1")
        self.assertEqual(len(model.strategy_shifts), 1)
        self.assertEqual(model.strategy_shifts[0].old_pattern, "sicilian")


class UnknownBucketTests(unittest.TestCase):
    def test_signature_distance_no_shared_channel(self) -> None:
        a = {"shape": [0.1, 0.2], "movement": None}
        b = {"shape": None, "movement": [0.3, 0.4]}
        self.assertEqual(signature_distance(a, b), 1.0)

    def test_signature_distance_shared_channel(self) -> None:
        a = {"shape": [0.0, 0.0]}
        b = {"shape": [1.0, 1.0]}
        d = signature_distance(a, b)
        # sqrt((1+1)/2) / 1 = sqrt(1) = 1.0
        self.assertAlmostEqual(d, 1.0)

    def test_item_joins_cluster_within_radius(self) -> None:
        bucket = UnknownBucket(radius=0.2)
        item1 = {"id": "i1", "signature": {"shape": [0.1, 0.2]}}
        c1 = bucket.add(item1)
        item2 = {"id": "i2", "signature": {"shape": [0.15, 0.25]}}
        c2 = bucket.add(item2)
        # Close enough (distance ~0.07) to join same cluster.
        self.assertEqual(c1, c2)

    def test_item_forms_new_cluster_outside_radius(self) -> None:
        bucket = UnknownBucket(radius=0.1)
        item1 = {"id": "i1", "signature": {"shape": [0.0, 0.0]}}
        c1 = bucket.add(item1)
        item2 = {"id": "i2", "signature": {"shape": [1.0, 1.0]}}
        c2 = bucket.add(item2)
        self.assertNotEqual(c1, c2)

    def test_ready_cluster_threshold(self) -> None:
        bucket = UnknownBucket(radius=0.5, ready_for_teaching=3)
        for i in range(3):
            bucket.add({"id": f"i{i}", "signature": {"shape": [0.1, 0.1]}})
        ready = bucket.ready_clusters()
        self.assertEqual(len(ready), 1)
        self.assertEqual(ready[0].status, "ready")


class MemorySystemTests(unittest.TestCase):
    def test_add_episode_and_query(self) -> None:
        ms = MemorySystem()
        ep = Episode(
            id="ep1",
            domain="chess",
            mode="normal",
            outcome="success",
            context_tags=["center_control"],
            agent_observations=[
                {"agent_id": "ego", "action": "move_piece", "outcome": "success"}
            ],
            timestamp=1.0,
        )
        ms.add_episode(ep)
        results = ms.query_memory([("mode", "normal")], top_k=5)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0].id, "ep1")

    def test_agent_model_retrieval(self) -> None:
        ms = MemorySystem()
        ms.observe("ego", "state_A", "move", "success")
        model = ms.get_agent_model("ego")
        self.assertEqual(model.kind, "ego")
        prediction = ms.predict_action("ego", "state_A")
        self.assertEqual(prediction, "move")

    def test_bucket_add(self) -> None:
        ms = MemorySystem()
        cid = ms.add_to_bucket(
            {"id": "u1", "signature": {"shape": [0.1, 0.2]}}
        )
        self.assertIsNotNone(cid)




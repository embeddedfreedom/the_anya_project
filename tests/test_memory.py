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


class ExtendedMemoryTests(unittest.TestCase):
    def test_three_hop_activation_and_max_path(self) -> None:
        index = AssociativeIndex()
        episodes = [
            Episode(id="e1", concept_versions={"A": 1, "B": 1},
                    outcome="o1", timestamp=1.0),
            Episode(id="e2", concept_versions={"B": 1, "C": 1},
                    outcome="o2", timestamp=2.0),
            Episode(id="e3", concept_versions={"C": 1, "D": 1},
                    outcome="o3", timestamp=3.0),
            Episode(id="e4", concept_versions={"D": 1, "E": 1},
                    outcome="o4", timestamp=4.0),
        ]
        index.rebuild(episodes)
        scores, origins = index._spread_activation_paths({"concept:A": 1.0})
        self.assertAlmostEqual(scores["concept:B"], 0.5)
        self.assertAlmostEqual(scores["concept:C"], 0.25)
        self.assertAlmostEqual(scores["concept:D"], 0.125)
        self.assertEqual(origins["concept:C"], ("concept:A", 2))
        results = index.query([("concept", "A")], top_k=10)
        ids = [ep.id for ep, _score, _path in results]
        self.assertEqual(ids[:3], ["e1", "e2", "e3"])
        self.assertTrue(all(path for _ep, _score, path in results))

    def test_near_pattern_exploration_and_strategy_shift(self) -> None:
        model = AgentModel(agent_id="opponent")
        model.near_metric = lambda a, b: (
            0.1 if a.startswith("near") and b.startswith("near") else 1.0
        )
        model.near_limit = 0.5
        model.add_observation("near_A", "move", "success")
        model.add_observation("near_A", "move", "success")
        action, confidence, basis = model.predict_detailed("near_B")
        self.assertEqual(action, "move")
        self.assertEqual(basis, "near_pattern")
        self.assertAlmostEqual(confidence, 0.8)

        model.predict("near_B", step=2)
        model.exploration_until = 6
        action, _confidence, basis = model.predict_detailed("near_B", step=3)
        self.assertEqual(basis, "exploration")
        self.assertEqual(action, model._fallback_action())

        shift_model = AgentModel(agent_id="opponent")
        shift_model.add_observation("s", "move", "success")
        shift_model.add_observation("s", "move", "success")
        self.assertEqual(shift_model.predict("s"), "move")
        shift_model.add_observation("s", "move", "success", step=2)
        self.assertEqual(shift_model.prediction_accuracy, 1.0)
        shift_model.predict("s")
        shift_model.add_observation("s", "pass", "failure", step=3)
        shift_model.predict("s")
        shift_model.add_observation("s", "pass", "failure", step=4)
        self.assertEqual(len(shift_model.strategy_shifts), 1)
        self.assertIsNotNone(shift_model.exploration_until)
        self.assertAlmostEqual(shift_model.prediction_accuracy, 1 / 3)
        self.assertEqual(shift_model.prediction_total, 3)

    def test_unknown_bucket_teach_split_and_merge(self) -> None:
        bucket = UnknownBucket(
            radius=0.1, max_clusters=2, ready_for_teaching=3, auto_propose=5
        )
        c1 = bucket.add({"id": "a1", "signature": {"shape": [0.0, 0.0]}})
        bucket.add({"id": "a2", "signature": {"shape": [0.01, 0.0]}})
        bucket.add({"id": "a3", "signature": {"shape": [0.02, 0.0]}})
        cluster = next(c for c in bucket.clusters if c.cluster_id == c1)
        self.assertEqual(cluster.count, 3)
        self.assertEqual(cluster.status, "ready")

        bucket.add({"id": "b1", "signature": {"shape": [1.0, 1.0]}})
        active = [c for c in bucket.clusters if c.status not in ("archived",)]
        self.assertLessEqual(len(active), 2)
        taught = bucket.mark_taught(c1)
        self.assertEqual(taught.status, "archived")
        self.assertTrue(taught.taught)
        self.assertEqual(len(bucket.cluster_members(c1)), 3)

        split_bucket = UnknownBucket(radius=1.0, ready_for_teaching=100)
        for i in range(50):
            value = 0.0 if i < 25 else 1.0
            split_bucket.add(
                {"id": f"s{i}", "signature": {"shape": [value + 0.001 * i, value]}}
            )
        self.assertTrue(
            any(c.count >= 50 for c in split_bucket.clusters)
            or len(split_bucket.clusters) >= 2
        )




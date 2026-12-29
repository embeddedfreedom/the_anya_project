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
"""Phase 2 persistence tests (Section 9.8)."""

import os
import unittest
import tempfile

from core.book import Concept, ObjectBook
from core.copy import WorldState, copy_world
from core.persistence import (
    SCHEMA_VERSION,
    append_episode,
    load_book,
    load_episodes,
    load_world,
    save_book,
    save_world,
)
from core.object import Object
from core.goal import Goal
from core.constraint import Constraint


class BookPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.path = os.path.join(self.tmpdir, "book.json")

    def tearDown(self) -> None:
        for name in os.listdir(self.tmpdir):
            os.remove(os.path.join(self.tmpdir, name))
        os.rmdir(self.tmpdir)

    def test_save_and_load_book_roundtrip(self) -> None:
        book = ObjectBook()
        concept = Concept(
            name="pawn",
            version=2,
            status="active",
            source="human_taught",
            class_type="object",
            signature_templates={"shape": [0.1, 0.2]},
            signature_valid={"shape": True},
            signature_weights={"shape": 1.0},
            properties={"color": "white"},
            allowed_actions=["move"],
            version_history=[{"version": 1, "change_type": "create"}],
        )
        book.add(concept)
        save_book(book, self.path)
        loaded = load_book(self.path)
        self.assertIn("pawn", loaded.concepts)
        loaded_concept = loaded.concepts["pawn"]
        self.assertEqual(loaded_concept.version, 2)
        self.assertEqual(loaded_concept.status, "active")
        self.assertEqual(loaded_concept.signature_templates, {"shape": [0.1, 0.2]})
        self.assertEqual(loaded_concept.properties, {"color": "white"})
        self.assertEqual(loaded_concept.allowed_actions, ["move"])

    def test_load_refuses_newer_schema(self) -> None:
        # Write a file with a future schema version.
        import json

        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump({"schema_version": SCHEMA_VERSION + 1, "concepts": {}}, fh)
        with self.assertRaises(__import__("core.persistence", fromlist=["PersistenceError"]).PersistenceError):
            load_book(self.path)

    def test_load_missing_file_is_critical(self) -> None:
        with self.assertRaises(__import__("core.persistence", fromlist=["PersistenceError"]).PersistenceError):
            load_book(os.path.join(self.tmpdir, "nonexistent.json"))


class WorldPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.path = os.path.join(self.tmpdir, "world.json")

    def tearDown(self) -> None:
        for name in os.listdir(self.tmpdir):
            os.remove(os.path.join(self.tmpdir, name))
        os.rmdir(self.tmpdir)

    def test_save_and_load_world_roundtrip(self) -> None:
        obj = Object(
            id="wp_e2",
            class_name="white_pawn",
            domain_state={"symbol": "P", "color": "white", "square": "e2"},
        )
        world = WorldState(
            world_id="world_0",
            step=0,
            time_step=1.0,
            timestamp=0.0,
            domain="chess",
            time_model="discrete",
            mode="normal",
            objects={"wp_e2": obj},
            goals=[
                Goal(
                    id="goal_1",
                    description="checkmate the opponent",
                    mode="normal",
                    success_condition="opponent has no legal move and is in check",
                )
            ],
            constraints=[
                Constraint(
                    id="c_king_safety",
                    category="king_safety",
                    weight=1.0,
                    hard=True,
                )
            ],
            deductions=[
                {
                    "concept": "COLLISION::L1",
                    "objects": {"obj_1": "wp_e2", "obj_2": "bp_e3"},
                    "step": 1,
                    "status": "provisional",
                }
            ],
        )
        save_world(world, self.path)
        loaded = load_world(self.path)
        self.assertEqual(loaded.world_id, "world_0")
        self.assertEqual(loaded.domain, "chess")
        self.assertEqual(loaded.mode, "normal")
        self.assertIn("wp_e2", loaded.objects)
        loaded_obj = loaded.objects["wp_e2"]
        self.assertEqual(loaded_obj.class_name, "white_pawn")
        self.assertEqual(loaded_obj.domain_state["symbol"], "P")
        self.assertEqual(loaded_obj.domain_state["square"], "e2")
        self.assertEqual(len(loaded.goals), 1)
        self.assertEqual(loaded.goals[0].description, "checkmate the opponent")
        self.assertEqual(len(loaded.constraints), 1)
        self.assertEqual(loaded.constraints[0].category, "king_safety")
        self.assertEqual(loaded.deductions, world.deductions)


class EpisodePersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.path = os.path.join(self.tmpdir, "episodes.jsonl")

    def tearDown(self) -> None:
        for name in os.listdir(self.tmpdir):
            os.remove(os.path.join(self.tmpdir, name))
        os.rmdir(self.tmpdir)

    def test_append_and_load_episodes(self) -> None:
        append_episode(
            self.path,
            {"episode_id": "ep1", "action": "move", "outcome": "success"},
        )
        append_episode(
            self.path,
            {"episode_id": "ep2", "action": "stop", "outcome": "blocked"},
        )
        episodes = load_episodes(self.path)
        self.assertEqual(len(episodes), 2)
        self.assertEqual(episodes[0]["episode_id"], "ep1")
        self.assertEqual(episodes[1]["action"], "stop")


class ExtendedPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self) -> None:
        from core.persistence import acknowledge_safe_mode, is_safe_mode

        if is_safe_mode():
            acknowledge_safe_mode()
        for root, _dirs, files in os.walk(self.tmpdir, topdown=False):
            for name in files:
                os.remove(os.path.join(root, name))
            for name in _dirs:
                os.rmdir(os.path.join(root, name))
        os.rmdir(self.tmpdir)

    def _path(self, name: str) -> str:
        return os.path.join(self.tmpdir, name)

    def test_book_envelope_and_schema_validation(self) -> None:
        import json
        from core.persistence import BOOK_RECORD_TYPE, is_safe_mode

        path = self._path("concepts.json")
        book = ObjectBook(
            [
                Concept(
                    name="pawn",
                    version=1,
                    status="active",
                    source="human_taught",
                )
            ]
        )
        save_book(book, path)
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
        self.assertEqual(payload["record_type"], BOOK_RECORD_TYPE)
        self.assertIn("updated_at", payload)
        self.assertIsInstance(payload["records"], list)

        # Corrupt record is quarantined, valid record still loads.
        payload["records"].append({"name": "bad", "version": 0})
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        loaded = load_book(path)
        self.assertEqual(sorted(loaded.concepts), ["pawn"])
        log_path = self._path("corruption.log")
        self.assertTrue(os.path.exists(log_path))
        with open(log_path, "r", encoding="utf-8") as fh:
            self.assertIn("invalid concept version", fh.read())

        # Critical load failure enters SAFE_MODE and can be acknowledged.
        from core.persistence import acknowledge_safe_mode

        bad_path = self._path("broken_concepts.json")
        with open(bad_path, "w", encoding="utf-8") as fh:
            fh.write("{not json")
        with self.assertRaises(Exception):
            load_book(bad_path)
        self.assertTrue(is_safe_mode())
        acknowledge_safe_mode()
        self.assertFalse(is_safe_mode())

    def test_jsonl_header_corruption_quarantine_and_newer_schema(self) -> None:
        import json
        from core.persistence import PersistenceError

        path = self._path("episodes.jsonl")
        append_episode(path, {"id": "ep1", "outcome": "success"})
        append_episode(path, {"id": "ep2", "outcome": "failure"})
        with open(path, "r", encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        header = json.loads(lines[0])
        self.assertEqual(header["schema_version"], SCHEMA_VERSION)
        self.assertEqual(header["record_type"], "episode")
        self.assertEqual(len(lines), 3)

        with open(path, "a", encoding="utf-8") as fh:
            fh.write("{corrupt line\n")
            fh.write(json.dumps({"id": "ep3", "outcome": "success"}) + "\n")
        stats: dict = {}
        episodes = load_episodes(path, stats=stats)
        self.assertEqual([e["id"] for e in episodes], ["ep1", "ep2", "ep3"])
        self.assertEqual(stats["loaded"], 3)
        self.assertEqual(stats["corrupted"], 1)  # malformed JSON line
        log_path = self._path("corruption.log")
        self.assertTrue(os.path.exists(log_path))

        newer = self._path("newer.jsonl")
        with open(newer, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"schema_version": SCHEMA_VERSION + 1,
                                 "record_type": "episode"}) + "\n")
        with self.assertRaises(PersistenceError):
            load_episodes(newer)

    def test_traces_and_discrepancies_roundtrip(self) -> None:
        import json
        from core.persistence import (
            DISCREPANCY_RECORD_TYPE,
            PersistenceError,
            append_discrepancy,
            append_trace,
            load_discrepancies,
            load_traces,
        )

        traces_path = self._path("traces.jsonl")
        append_trace(
            traces_path,
            {"trace_id": "t1", "domain": "chess", "selected": "x",
             "candidates": []},
        )
        traces = load_traces(traces_path)
        self.assertEqual(len(traces), 1)
        self.assertEqual(traces[0]["trace_id"], "t1")

        disc_path = self._path("discrepancies.jsonl")
        append_discrepancy(
            disc_path,
            {
                "id": "disc_000001",
                "domain": "chess",
                "kind": "fail_safe",
                "severity": "critical",
                "expected": {"selected_action": True},
                "actual": {"selected": None},
                "context": {"mode": "normal"},
                "timestamp": 123.0,
            },
        )
        with open(disc_path, "r", encoding="utf-8") as fh:
            header = json.loads(fh.readline())
        self.assertEqual(header["record_type"], DISCREPANCY_RECORD_TYPE)
        self.assertEqual(header["schema_version"], SCHEMA_VERSION)

        # Status change appends a fresh snapshot with the same id; load folds
        # to the latest snapshot while preserving first-seen order.
        append_discrepancy(
            disc_path,
            {
                "id": "disc_000001",
                "domain": "chess",
                "kind": "fail_safe",
                "severity": "critical",
                "status": "resolved",
                "resolution": {"kind": "domain_code_edit", "ref": "abc"},
                "timestamp": 123.0,
            },
        )
        append_discrepancy(
            disc_path,
            {
                "id": "disc_000002",
                "domain": "maze",
                "kind": "unknown_object",
                "timestamp": 124.0,
            },
        )
        loaded = load_discrepancies(disc_path)
        self.assertEqual([r["id"] for r in loaded], ["disc_000001", "disc_000002"])
        self.assertEqual(loaded[0]["status"], "resolved")
        self.assertEqual(loaded[0]["resolution"]["kind"], "domain_code_edit")
        self.assertEqual(loaded[1]["status"], "open")
        self.assertEqual(loaded[1]["severity"], "warning")
        self.assertEqual(loaded[1]["schema_version"], SCHEMA_VERSION)

        # Corrupt lines are quarantined and counted; valid records survive.
        with open(disc_path, "a", encoding="utf-8") as fh:
            fh.write("{corrupt discrepancy\n")
        stats: dict = {}
        loaded = load_discrepancies(disc_path, stats=stats)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(stats["corrupted"], 1)
        self.assertEqual(stats["loaded"], 2)

        # Invalid append payloads and newer schemas are refused.
        with self.assertRaises(PersistenceError):
            append_discrepancy(
                self._path("bad.jsonl"),
                {"id": "x", "domain": "d", "kind": "nope"},
            )
        with self.assertRaises(PersistenceError):
            append_discrepancy(
                self._path("future.jsonl"),
                {"id": "x", "domain": "d", "kind": "fail_safe",
                 "schema_version": SCHEMA_VERSION + 1},
            )

    def test_agent_model_and_unknown_bucket_roundtrip(self) -> None:
        from core.memory import MemorySystem
        from core.persistence import (
            load_agents,
            load_unknown_bucket,
            save_agents,
            save_unknown_bucket,
        )
        from core.policy import AgentObservation, StrategyShift

        memory = MemorySystem()
        memory.observe("opponent", "state_A", "move", "success", episode_id="ep1")
        memory.observe("opponent", "state_A", "move", "failure", episode_id="ep2")
        model = memory.get_agent_model("opponent")
        model.record_strategy_shift("pass", "move", "ep2")
        agents_path = self._path("agents.json")
        save_agents(memory, agents_path)
        loaded = load_agents(agents_path)
        self.assertIn("opponent", loaded)
        restored = loaded["opponent"]
        self.assertEqual(len(restored.observations), 2)
        self.assertIsInstance(restored.observations[0], AgentObservation)
        self.assertEqual(len(restored.strategy_shifts), 1)
        self.assertIsInstance(restored.strategy_shifts[0], StrategyShift)
        self.assertEqual(restored.predict("state_A"), "move")

        cid = memory.add_to_bucket(
            {"id": "u1", "signature": {"shape": [0.1, 0.2]}}
        )
        bucket_path = self._path("unknown_bucket.json")
        save_unknown_bucket(memory.bucket, bucket_path)
        restored_bucket = load_unknown_bucket(bucket_path)
        self.assertEqual(len(restored_bucket.clusters), 1)
        self.assertEqual(restored_bucket.clusters[0].cluster_id, cid)
        self.assertEqual(len(restored_bucket.cluster_members(cid)), 1)

    def test_callable_registry_descriptors_no_code(self) -> None:
        import json
        from core.persistence import (
            is_registry_descriptor,
            serialize_callable,
        )

        def my_predicate(world):
            return True

        descriptor = serialize_callable(my_predicate, "my_predicate", 2, {"x": 1})
        self.assertTrue(is_registry_descriptor(descriptor))
        self.assertEqual(
            descriptor,
            {"registry_name": "my_predicate", "version": 2,
             "parameters": {"x": 1}},
        )
        world = WorldState(
            world_id="w0", step=0, time_step=1.0, timestamp=0.0,
            domain="test", time_model="discrete", mode="normal", objects={},
            goals=[
                Goal(
                    id="g1",
                    description="goal",
                    mode="normal",
                    predicate=my_predicate,
                )
            ],
        )
        path = self._path("world.json")
        save_world(world, path)
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        self.assertNotIn("def my_predicate", text)
        payload = json.loads(text)
        goal_record = payload["records"][0]["goals"][0]
        self.assertTrue(is_registry_descriptor(goal_record["predicate"]))
        loaded = load_world(path)
        self.assertTrue(is_registry_descriptor(loaded.goals[0].predicate))

    def test_backup_restore_and_migration(self) -> None:
        import json
        from core.persistence import backup, migrate_file, restore_backup

        path = self._path("legacy.json")
        payload = {
            "schema_version": 0,
            "record_type": "concept",
            "records": [],
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        backup_path = backup(path)
        self.assertEqual(backup_path, path + ".bak")
        self.assertTrue(os.path.exists(backup_path))

        def migration(old: dict) -> dict:
            old["records"] = [{"name": "migrated"}]
            return old

        migrated = migrate_file(path, migration, record_type="concept")
        self.assertEqual(migrated["schema_version"], SCHEMA_VERSION)
        self.assertEqual(migrated["records"], [{"name": "migrated"}])
        with open(path, "r", encoding="utf-8") as fh:
            current = json.load(fh)
        self.assertEqual(current["schema_version"], SCHEMA_VERSION)

        os.remove(path)
        restore_backup(path)
        with open(path, "r", encoding="utf-8") as fh:
            restored = json.load(fh)
        self.assertEqual(restored["schema_version"], 0)


if __name__ == "__main__":
    unittest.main()

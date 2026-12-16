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
            id="job_A",
            class_name="job",
            domain_state={"resource": "R1", "start": 7, "duration": 4, "deadline": 10},
        )
        world = WorldState(
            world_id="world_0",
            step=0,
            time_step=1.0,
            timestamp=0.0,
            domain="scheduling",
            time_model="event",
            mode="normal",
            objects={"job_A": obj},
            goals=[
                Goal(
                    id="goal_1",
                    description="meet deadlines",
                    mode="normal",
                    success_condition="all jobs meet deadlines",
                )
            ],
            constraints=[
                Constraint(
                    id="c_deadline",
                    category="deadline",
                    weight=1.0,
                    hard=True,
                )
            ],
        )
        save_world(world, self.path)
        loaded = load_world(self.path)
        self.assertEqual(loaded.world_id, "world_0")
        self.assertEqual(loaded.domain, "scheduling")
        self.assertEqual(loaded.mode, "normal")
        self.assertIn("job_A", loaded.objects)
        loaded_obj = loaded.objects["job_A"]
        self.assertEqual(loaded_obj.class_name, "job")
        self.assertEqual(loaded_obj.domain_state["resource"], "R1")
        self.assertEqual(loaded_obj.domain_state["start"], 7)
        self.assertEqual(len(loaded.goals), 1)
        self.assertEqual(loaded.goals[0].description, "meet deadlines")
        self.assertEqual(len(loaded.constraints), 1)
        self.assertEqual(loaded.constraints[0].category, "deadline")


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


if __name__ == "__main__":
    unittest.main()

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
"""Discrepancy log and human-retraining loop tests (Section 9.7)."""

import os
import shutil
import tempfile
import unittest

from core.book import Concept, ObjectBook
from core.constraint import Constraint
from core.copy import WorldState
from core.engine import EngineConfig, ThoughtEngine
from core.errors import FailSafeRequired, PerceptionError, PluginError
from core.goal import Goal
from core.memory import (
    DISCREPANCY_KINDS,
    Discrepancy,
    DiscrepancyLog,
    MemorySystem,
    UnknownBucket,
)
from core.object import Object
from core.profile import ActionSchema, DomainProfile
from core.reader import PerceptionPlugin, PerceptionResult, ReaderRegistry
from core.teacher import TeacherError, compile_rule
from domains.chess import PROFILE as CHESS_PROFILE
from domains.chess import make_world as make_chess_world


class DiscrepancyModelTests(unittest.TestCase):
    def test_defaults_and_roundtrip(self) -> None:
        record = Discrepancy(
            id="disc_000001",
            domain="chess",
            kind="fail_safe",
            severity="critical",
            episode_id="ep_000001",
            decision_trace_id="trace_1",
            expected={"selected_action": True},
            actual={"selected": None},
            context={"mode": "normal", "nested": {"values": [1, 2, 3]}},
        )
        payload = record.to_dict()
        self.assertEqual(payload["status"], "open")
        self.assertIsNone(payload["resolution"])
        self.assertGreater(payload["timestamp"], 0.0)
        self.assertEqual(payload["schema_version"], 1)
        restored = Discrepancy.from_dict(payload)
        self.assertEqual(restored.id, "disc_000001")
        self.assertEqual(restored.kind, "fail_safe")
        self.assertEqual(restored.severity, "critical")
        self.assertEqual(restored.episode_id, "ep_000001")
        self.assertEqual(restored.decision_trace_id, "trace_1")
        self.assertEqual(restored.expected, {"selected_action": True})
        self.assertEqual(restored.context["nested"]["values"], [1, 2, 3])

    def test_enum_validation(self) -> None:
        self.assertIn("projection_error", DISCREPANCY_KINDS)
        self.assertIn("reader_failure", DISCREPANCY_KINDS)
        self.assertIn("human_flag", DISCREPANCY_KINDS)
        for kwargs in (
            {"id": "", "domain": "d", "kind": "fail_safe"},
            {"id": "x", "domain": "", "kind": "fail_safe"},
            {"id": "x", "domain": "d", "kind": "bogus"},
            {"id": "x", "domain": "d", "kind": "fail_safe", "severity": "huge"},
            {"id": "x", "domain": "d", "kind": "fail_safe", "status": "closed"},
            {"id": "x", "domain": "d", "kind": "fail_safe", "expected": [1]},
            {"id": "x", "domain": "d", "kind": "fail_safe", "resolution": {"kind": "x"}},
        ):
            with self.assertRaises(ValueError):
                Discrepancy(**kwargs)
        with self.assertRaises(ValueError):
            Discrepancy.from_dict({"id": "x"})

    def test_payload_sanitization(self) -> None:
        record = Discrepancy(
            id="disc_000002",
            domain="d",
            kind="human_flag",
            context={
                "nan": float("nan"),
                "inf": float("inf"),
                "long": "x" * 5000,
            },
        )
        payload = record.to_dict()
        self.assertEqual(payload["context"]["nan"], "NaN")
        self.assertEqual(payload["context"]["inf"], "Infinity")
        self.assertEqual(len(payload["context"]["long"]), 2048)


class DiscrepancyLogTests(unittest.TestCase):
    def test_dedup_bounds_and_stats(self) -> None:
        log = DiscrepancyLog(max_entries=3, dedup_window=8)
        first = log.log(
            domain="chess",
            kind="fail_safe",
            severity="critical",
            episode_id="ep1",
            expected={"a": 1},
            actual={"b": 2},
            context={"m": "normal"},
        )
        duplicate = log.log(
            domain="chess",
            kind="fail_safe",
            severity="critical",
            episode_id="ep1",
            expected={"a": 1},
            actual={"b": 2},
            context={"m": "normal"},
        )
        self.assertIs(duplicate, first)
        self.assertEqual(log.deduplicated_count, 1)
        self.assertEqual(len(log.entries), 1)

        log.log(domain="chess", kind="reader_failure", episode_id="ep2")
        log.log(domain="chess", kind="projection_error", episode_id="ep3")
        log.log(domain="maze", kind="unknown_object", episode_id="ep4")
        self.assertEqual(len(log.entries), 3)
        self.assertEqual(log.evicted_count, 1)
        self.assertIsNone(log.get(first.id))
        stats = log.stats()
        self.assertEqual(stats["total"], 3)
        self.assertEqual(stats["evicted"], 1)
        self.assertEqual(stats["deduplicated"], 1)
        self.assertEqual(stats["by_kind"]["reader_failure"], 1)
        self.assertEqual(stats["by_status"]["open"], 3)

        # A resolved duplicate does not suppress a new open occurrence.
        resolved = log.resolve(
            log.entries[0].id,
            {"kind": "domain_code_edit", "ref": "commit_abc"},
        )
        assert resolved is not None
        fresh = log.log(
            domain="chess",
            kind="reader_failure",
            episode_id="ep2",
        )
        self.assertNotEqual(fresh.id, resolved.id)

    def test_review_resolve_dismiss_lifecycle(self) -> None:
        log = DiscrepancyLog()
        self.assertIsNone(log.mark_reviewed("missing"))

        record = log.log(domain="chess", kind="human_flag")
        reviewed = log.mark_reviewed(record.id, reviewed_by="alice", note="check")
        assert reviewed is not None
        self.assertEqual(reviewed.status, "reviewed")
        self.assertEqual(reviewed.reviewed_by, "alice")
        self.assertEqual(reviewed.context["review_note"], "check")
        with self.assertRaises(ValueError):
            log.mark_reviewed(record.id)

        with self.assertRaises(ValueError):
            log.resolve(record.id, {"kind": "not_a_kind"})
        resolved = log.resolve(
            record.id,
            {"kind": "teacher_rule", "ref": "mountain v1"},
            reviewed_by="alice",
        )
        assert resolved is not None
        self.assertEqual(resolved.status, "resolved")
        self.assertEqual(resolved.resolution["kind"], "teacher_rule")
        self.assertEqual(resolved.resolution["ref"], "mountain v1")
        self.assertEqual(resolved.resolution["note"], "")
        self.assertIsNotNone(resolved.reviewed_at)
        with self.assertRaises(ValueError):
            log.resolve(record.id, {"kind": "no_action"})
        with self.assertRaises(ValueError):
            log.dismiss(record.id)

        second = log.log(domain="maze", kind="unknown_object")
        dismissed = log.dismiss(second.id, note="not a bug", reviewed_by="bob")
        assert dismissed is not None
        self.assertEqual(dismissed.status, "dismissed")
        self.assertEqual(dismissed.resolution["kind"], "no_action")
        self.assertEqual(dismissed.resolution["note"], "not a bug")
        self.assertEqual(dismissed.reviewed_by, "bob")
        self.assertEqual(log.open_discrepancies(), [])

    def test_memory_system_api_and_persistence(self) -> None:
        tmpdir = tempfile.mkdtemp()
        try:
            path = os.path.join(tmpdir, "discrepancies.jsonl")
            memory = MemorySystem(discrepancy_log_path=path)
            record = memory.log_discrepancy(
                domain="chess",
                kind="misclassification",
                episode_id="ep1",
                decision_trace_id="t1",
                expected={"class": "pawn"},
                actual={"class": "knight"},
            )
            self.assertEqual(record.id, "disc_000001")
            with open(path, "r", encoding="utf-8") as fh:
                lines = fh.read().splitlines()
            self.assertEqual(len(lines), 2)  # header + snapshot

            memory.review_discrepancy(record.id, reviewed_by="human")
            memory.resolve_discrepancy(
                record.id,
                {"kind": "concept_edit", "ref": "pawn v2"},
                reviewed_by="human",
            )
            flagged = memory.flag_discrepancy(
                domain="chess",
                episode_id="ep2",
                decision_trace_id="t2",
                expected={"action": "e4"},
                actual={"action": "d4"},
                context={"human": True},
            )
            self.assertEqual(flagged.kind, "human_flag")
            self.assertEqual(len(memory.open_discrepancies()), 1)

            # Reload folds the repeated id snapshots to the latest status.
            restored = MemorySystem(discrepancy_log_path=path)
            self.assertIsNone(restored.discrepancy_load_error)
            loaded = restored.get_discrepancy("disc_000001")
            assert loaded is not None
            self.assertEqual(loaded.status, "resolved")
            self.assertEqual(loaded.resolution["kind"], "concept_edit")
            self.assertEqual(loaded.resolution["ref"], "pawn v2")
            self.assertEqual(loaded.reviewed_by, "human")
            self.assertEqual(loaded.episode_id, "ep1")
            self.assertEqual(loaded.decision_trace_id, "t1")
            self.assertIsNotNone(restored.get_discrepancy("disc_000002"))
            # New ids continue after the loaded counter.
            next_record = restored.log_discrepancy(domain="chess", kind="fail_safe")
            self.assertEqual(next_record.id, "disc_000003")
        finally:
            shutil.rmtree(tmpdir)

    def test_persistence_failure_never_breaks_logging_or_decisions(self) -> None:
        tmpdir = tempfile.mkdtemp()
        try:
            memory = MemorySystem(discrepancy_log_path=tmpdir)
            record = memory.log_discrepancy(domain="chess", kind="fail_safe")
            self.assertEqual(record.status, "open")
            self.assertGreaterEqual(memory.discrepancy_persistence_errors, 1)
            world = make_chess_world()
            trace = ThoughtEngine(
                CHESS_PROFILE,
                memory,
                EngineConfig(horizon=2, max_projections=0),
            ).decide(world, CHESS_PROFILE, trace_id="t_persist_fail")
            self.assertTrue(trace["fail_safe"]["invoked"])
            self.assertEqual(trace["fail_safe"]["hook"], "game_over")
            self.assertTrue(trace["discrepancy_ids"])
        finally:
            shutil.rmtree(tmpdir)


class ObjectAndTeacherDiscrepancyTests(unittest.TestCase):
    def test_disputed_classification_logs_misclassification(self) -> None:
        concept_a = Concept(
            name="alpha", status="active", source="human_taught",
            signature_templates={"shape": [0.1, 0.2, 0.3]},
            signature_valid={"shape": True},
        )
        concept_b = Concept(
            name="beta", status="active", source="human_taught",
            signature_templates={"shape": [0.1, 0.2, 0.31]},
            signature_valid={"shape": True},
        )
        obj = Object(
            id="x1", class_name="x",
            signature={"shape": [0.1, 0.2, 0.3]},
            signature_valid={"shape": True},
        )
        plain = ObjectBook([concept_a, concept_b]).classify(obj)
        self.assertEqual(plain.status, "DISPUTED")

        fresh_book = ObjectBook([
            Concept(**{**concept_a.__dict__, "match_count": 0, "dispute_count": 0}),
            Concept(**{**concept_b.__dict__, "match_count": 0, "dispute_count": 0}),
        ])
        memory = MemorySystem()
        result = fresh_book.classify(
            obj,
            memory=memory,
            domain="terrain",
            episode_id="ep_terrain",
            decision_trace_id="trace_terrain",
        )
        self.assertEqual(result.status, "DISPUTED")
        entries = memory.discrepancies.all()
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry.kind, "misclassification")
        self.assertEqual(entry.domain, "terrain")
        self.assertEqual(entry.episode_id, "ep_terrain")
        self.assertEqual(entry.decision_trace_id, "trace_terrain")
        self.assertEqual(entry.actual["status"], "DISPUTED")
        self.assertEqual(len(entry.actual["candidates"]), 2)

    def test_teacher_rejection_and_unknown_object_teaching(self) -> None:
        memory = MemorySystem()
        book = ObjectBook()
        text = """concept barrel:
  matches object?
  actions [move]"""
        compile_rule(text, book, memory=memory, domain="terrain")
        self.assertEqual(memory.discrepancies.all(), [])

        with self.assertRaises(TeacherError):
            compile_rule(text, book, memory=memory, domain="terrain")
        rejections = [
            d for d in memory.discrepancies.all()
            if d.kind == "teacher_rejection"
        ]
        self.assertEqual(len(rejections), 1)
        self.assertEqual(rejections[0].domain, "terrain")
        self.assertEqual(rejections[0].severity, "warning")
        self.assertEqual(rejections[0].actual["rule_accepted"], False)
        self.assertIn("already exists", rejections[0].actual["error"])
        self.assertIsNone(rejections[0].episode_id)

        # Teaching a bucket cluster logs unknown_object linked to the teach episode.
        bucket = UnknownBucket()
        cluster_id = bucket.add(
            {"id": "u1", "signature": {"shape": [0.1, 0.2]},
             "terrain_type": "mountain"}
        )
        positive = Object(
            id="obj_m",
            class_name="terrain",
            domain_state={"terrain_type": "mountain"},
        )
        rule = """concept mountain:
  when has_property(terrain_type, mountain)
  properties symbol: mountain, terrain_type: mountain
  actions []
  threshold 0.3"""
        concept = compile_rule(
            rule,
            ObjectBook(),
            positive_example=positive,
            bucket=bucket,
            cluster_id=cluster_id,
            memory=memory,
            domain="terrain",
        )
        self.assertEqual(concept.name, "mountain")
        unknown_logs = [
            d for d in memory.discrepancies.all()
            if d.kind == "unknown_object"
        ]
        self.assertEqual(len(unknown_logs), 1)
        entry = unknown_logs[0]
        self.assertEqual(entry.severity, "info")
        self.assertEqual(entry.episode_id, "teach_mountain")
        self.assertEqual(entry.actual["taught_concept"], "mountain")
        self.assertEqual(entry.actual["cluster_id"], cluster_id)
        self.assertEqual(entry.expected, {"object_state": "known"})

    def test_teacher_logging_failure_never_masks_teacher_results(self) -> None:
        class BrokenLogMemory:
            def add_episode(self, episode) -> None:
                pass

            def log_discrepancy(self, **kwargs):
                raise RuntimeError("log unavailable")

        broken = BrokenLogMemory()
        book = ObjectBook()
        text = """concept barrel2:
  matches object?
  actions [move]"""
        compile_rule(text, book, memory=broken)
        with self.assertRaises(TeacherError):
            compile_rule(text, book, memory=broken)
        self.assertIn("barrel2", book.concepts)

        bucket = UnknownBucket()
        cid = bucket.add({"id": "u2", "signature": {"shape": [0.1, 0.2]}})
        positive = Object(
            id="obj_hill", class_name="terrain",
            domain_state={"terrain_type": "hill"},
        )
        rule = """concept hill:
  when has_property(terrain_type, hill)
  properties symbol: hill, terrain_type: hill
  actions []"""
        concept = compile_rule(
            rule, ObjectBook(), positive_example=positive,
            bucket=bucket, cluster_id=cid, memory=broken,
        )
        self.assertEqual(concept.name, "hill")


class ReaderDiscrepancyTests(unittest.TestCase):
    class StaticPlugin(PerceptionPlugin):
        name = "static_reader"
        version = "1.0"
        modalities = ["frame"]
        supported_domains = ["testdom"]

        def __init__(self, result=None, error=None) -> None:
            self.result = result
            self.error = error

        def read(self, raw_input, context):
            if self.error is not None:
                raise self.error
            return self.result

    def test_missing_plugin_logs_reader_failure(self) -> None:
        memory = MemorySystem()
        registry = ReaderRegistry(memory=memory, domain="testdom")
        with self.assertRaises(PluginError):
            registry.read("testdom", "raw")
        entry = memory.discrepancies.all()[0]
        self.assertEqual(entry.kind, "reader_failure")
        self.assertEqual(entry.severity, "critical")
        self.assertEqual(entry.domain, "testdom")
        self.assertIsNone(entry.actual["plugin"])

    def test_plugin_exception_disables_and_logs(self) -> None:
        memory = MemorySystem()
        registry = ReaderRegistry(memory=memory, domain="testdom")
        plugin = self.StaticPlugin(error=RuntimeError("decoder broke"))
        registry.register(plugin)
        with self.assertRaises(PluginError):
            registry.read("testdom", "raw")
        self.assertIn("static_reader", registry.disabled)
        entries = memory.discrepancies.all()
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry.kind, "reader_failure")
        self.assertEqual(entry.severity, "critical")
        self.assertEqual(entry.actual["exception_type"], "RuntimeError")
        self.assertTrue(entry.actual["disabled"])
        self.assertIn("decoder broke", entry.actual["message"])

        with self.assertRaises(PluginError):
            registry.read("testdom", "raw")
        self.assertEqual(len(memory.discrepancies.all()), 2)
        self.assertIsNone(memory.discrepancies.all()[-1].actual["plugin"])

    def test_three_degraded_frames_trigger_fail_safe(self) -> None:
        memory = MemorySystem()
        registry = ReaderRegistry(memory=memory, domain="testdom")
        degraded = PerceptionResult(
            frame_id="f1", timestamp=0.0, objects=[],
            degraded=True, errors=["blurred frame"],
        )
        registry.register(self.StaticPlugin(result=degraded))
        with self.assertRaises(PerceptionError):
            registry.read("testdom", "raw")
        with self.assertRaises(PerceptionError):
            registry.read("testdom", "raw")
        with self.assertRaises(FailSafeRequired):
            registry.read("testdom", "raw")
        entries = memory.discrepancies.all()
        self.assertEqual(len(entries), 3)
        self.assertEqual(entries[0].actual["degraded"], True)
        self.assertEqual(entries[2].severity, "critical")
        self.assertEqual(registry.consecutive_failures, 3)

    def test_prediction_error_logged_on_mismatch(self) -> None:
        memory = MemorySystem()
        memory.observe("ego", "state_A", "move", "success")
        memory.observe("ego", "state_A", "move", "success")
        self.assertEqual(memory.predict_action("ego", "state_A"), "move")
        memory.observe(
            "ego", "state_A", "pass", "failure",
            episode_id="ep_predict", domain="chess",
            decision_trace_id="trace_predict",
        )
        entries = [
            d for d in memory.discrepancies.all()
            if d.kind == "prediction_error"
        ]
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry.episode_id, "ep_predict")
        self.assertEqual(entry.decision_trace_id, "trace_predict")
        self.assertEqual(entry.expected, {"action": "move"})
        self.assertEqual(entry.actual, {"action": "pass"})
        self.assertEqual(entry.context["agent_id"], "ego")


class StubProfile(DomainProfile):
    """Minimal domain profile exercising engine discrepancy paths."""

    def __init__(
        self,
        *,
        action_error: bool = False,
        evaluate_result: dict | None = None,
        soft_constraint: bool = False,
        prediction_hook_error: bool = False,
        agent_ids: list[str] | None = None,
    ) -> None:
        constraints = []
        if soft_constraint:
            constraints = [
                Constraint(
                    id="soft_c1",
                    category="legality",
                    weight=1.0,
                    hard=False,
                    predicate=lambda world, cand: (0.4, "soft rule broken"),
                )
            ]
        super().__init__(
            name="testdom",
            state_schema={"fields": []},
            state_space="grid",
            time_kind="discrete",
            action_schemas=[ActionSchema(name="move", primitive="move")],
            modes={},
            constraints=constraints,
            fail_safe="stop_now",
            configuration={"unknown_policy": "permissive"},
        )
        self.action_error = action_error
        self.evaluate_result = evaluate_result
        self.prediction_hook_error = prediction_hook_error
        self._agent_ids = agent_ids or []

    def active_agent_ids(self, world):
        return list(self._agent_ids)

    def generate_candidates(self, world, agent_id):
        return [{"action": "move", "action_id": "move(x)", "x": 1}]

    def apply_candidate(self, world, candidate):
        if self.action_error:
            raise RuntimeError("projection boom")

    def evaluate_candidate(self, world, candidate, mode):
        if self.evaluate_result is not None:
            return dict(self.evaluate_result)
        return {"feasible": True, "cost": 0.1}

    def predict_agent_action(self, world, agent_id):
        if self.prediction_hook_error:
            raise ValueError("predictor boom")
        return None

    def invoke_fail_safe(self, world):
        return {"invoked": True, "hook": "stop_now", "result": "stopped"}


def make_stub_world(domain: str = "testdom") -> WorldState:
    return WorldState(
        world_id="w0",
        step=0,
        time_step=1.0,
        domain=domain,
        time_model="discrete",
        mode="normal",
        objects={},
        goals=[Goal(id="g1", description="goal", mode="normal")],
        context={"agent_id": "ego"},
    )


class EngineDiscrepancyTests(unittest.TestCase):
    def test_fail_safe_links_episode_and_trace(self) -> None:
        memory = MemorySystem()
        engine = ThoughtEngine(
            CHESS_PROFILE, memory,
            EngineConfig(horizon=2, max_projections=0),
        )
        trace = engine.decide(
            make_chess_world(), CHESS_PROFILE, trace_id="trace_fs"
        )
        self.assertIsNone(trace["selected"])
        self.assertEqual(trace["fail_safe"]["hook"], "game_over")
        fail_safe_logs = [
            d for d in memory.discrepancies.all() if d.kind == "fail_safe"
        ]
        self.assertEqual(len(fail_safe_logs), 1)
        entry = fail_safe_logs[0]
        self.assertEqual(entry.domain, "chess")
        self.assertEqual(entry.severity, "critical")
        self.assertEqual(entry.episode_id, memory.episodes[-1].id)
        self.assertEqual(entry.episode_id, "ep_000001")
        self.assertEqual(entry.decision_trace_id, "trace_fs")
        self.assertIn(entry.id, trace["discrepancy_ids"])
        self.assertEqual(trace["discrepancy_ids"], [entry.id])
        self.assertEqual(
            memory.episodes[0].decision_trace_id, "trace_fs"
        )

    def test_reader_errors_and_disputed_world_objects_logged(self) -> None:
        memory = MemorySystem()
        world = make_chess_world()
        world.context["reader_errors"] = ["bad frame"]
        first_id = next(iter(world.objects))
        world.objects[first_id].state = "DISPUTED"
        engine = ThoughtEngine(
            CHESS_PROFILE, memory,
            EngineConfig(horizon=2, max_projections=0),
        )
        trace = engine.decide(world, CHESS_PROFILE, trace_id="trace_pre")
        kinds = {d.kind for d in memory.discrepancies.all()}
        self.assertIn("reader_failure", kinds)
        self.assertIn("misclassification", kinds)
        reader_entry = next(
            d for d in memory.discrepancies.all()
            if d.kind == "reader_failure"
        )
        self.assertEqual(reader_entry.actual["reader_errors"], ["bad frame"])
        self.assertEqual(reader_entry.decision_trace_id, "trace_pre")
        self.assertTrue(trace["discrepancy_ids"])

    def test_projection_error_trigger(self) -> None:
        memory = MemorySystem()
        profile = StubProfile(action_error=True)
        trace = ThoughtEngine(profile, memory).decide(
            make_stub_world(), profile, trace_id="trace_proj"
        )
        self.assertIsNone(trace["selected"])
        projection_logs = [
            d for d in memory.discrepancies.all()
            if d.kind == "projection_error"
        ]
        self.assertEqual(len(projection_logs), 1)
        entry = projection_logs[0]
        self.assertEqual(entry.severity, "warning")
        self.assertEqual(entry.actual["event_type"], "projection_error")
        self.assertIn("projection boom", entry.actual["message"])
        self.assertEqual(entry.decision_trace_id, "trace_proj")
        self.assertIn(entry.id, trace["discrepancy_ids"])
        self.assertTrue(any(
            d.kind == "fail_safe" for d in memory.discrepancies.all()
        ))

    def test_prediction_hook_error_trigger(self) -> None:
        memory = MemorySystem()
        profile = StubProfile(
            prediction_hook_error=True, agent_ids=["ego", "other"]
        )
        engine = ThoughtEngine(profile, memory, EngineConfig(horizon=2))
        trace = engine.decide(make_stub_world(), profile, trace_id="trace_pred")
        projection_logs = [
            d for d in memory.discrepancies.all()
            if d.kind == "projection_error"
            and d.actual.get("event_type") == "prediction_error"
        ]
        self.assertEqual(len(projection_logs), 1)
        entry = projection_logs[0]
        self.assertEqual(entry.actual["exception_type"], "ValueError")
        self.assertIn("predictor boom", entry.actual["message"])
        self.assertIn(entry.id, trace["discrepancy_ids"])

    def test_constraint_contradiction_trigger(self) -> None:
        memory = MemorySystem()
        profile = StubProfile(
            evaluate_result={
                "feasible": False,
                "hard_violations": ["legality: impossible state"],
                "total_violation": 1.0,
                "cost": 1.0,
            }
        )
        trace = ThoughtEngine(profile, memory).decide(
            make_stub_world(), profile, trace_id="trace_contra"
        )
        self.assertIsNone(trace["selected"])
        contradiction_logs = [
            d for d in memory.discrepancies.all()
            if d.kind == "constraint_contradiction"
        ]
        self.assertEqual(len(contradiction_logs), 1)
        entry = contradiction_logs[0]
        self.assertEqual(entry.severity, "critical")
        self.assertTrue(entry.actual["hard_violations"])
        self.assertEqual(
            entry.actual["hard_violations"][0]["detail"],
            "legality: impossible state",
        )
        self.assertEqual(entry.decision_trace_id, "trace_contra")
        self.assertIn(entry.id, trace["discrepancy_ids"])

    def test_constraint_override_trigger(self) -> None:
        memory = MemorySystem()
        profile = StubProfile(
            soft_constraint=True,
            evaluate_result={"feasible": True, "cost": 0.2},
        )
        trace = ThoughtEngine(profile, memory).decide(
            make_stub_world(), profile, trace_id="trace_override"
        )
        self.assertIsNotNone(trace["selected"])
        self.assertEqual(trace["constraints_overridden"], ["soft_c1"])
        override_logs = [
            d for d in memory.discrepancies.all()
            if d.kind == "constraint_override"
        ]
        self.assertEqual(len(override_logs), 1)
        entry = override_logs[0]
        self.assertEqual(entry.severity, "info")
        self.assertEqual(entry.actual["constraints_overridden"], ["soft_c1"])
        self.assertEqual(entry.actual["selected"], trace["selected"])
        self.assertIn(entry.id, trace["discrepancy_ids"])
        self.assertEqual(
            [d.kind for d in memory.discrepancies.all()],
            ["constraint_override"],
        )

    def test_discrepancy_logging_failure_does_not_break_decision(self) -> None:
        class BrokenMemory(MemorySystem):
            def log_discrepancy(self, **kwargs):
                raise RuntimeError("disk unavailable")

        memory = BrokenMemory()
        engine = ThoughtEngine(StubProfile(), memory)
        trace = engine.decide(make_stub_world(), StubProfile(), trace_id="t_ok")
        self.assertEqual(trace["discrepancy_ids"], [])
        self.assertIsNotNone(trace["selected"])


if __name__ == "__main__":
    unittest.main()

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
"""Tests for runtime induction, layer caps, compiled rules, and chaining."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.book import Concept, ObjectBook
from core.engine import EngineConfig, ThoughtEngine
from core.generalize import (
    evaluate_concept_chain,
    extract_instance_descriptor,
    generalise_from_multiple,
    induce_from_interaction,
    log_unruled_concept,
    match_concept_against_objects,
)
from core.memory import MemorySystem
from core.object import Object
from core.teacher import TeacherError, deduce_from, teach_instance
from domains.av import PROFILE as AV_PROFILE, make_world as make_av_world


def _mk(oid: str, cls: str, supertype: str = "rigid_body",
        relations: dict | None = None,
        affordances: list[str] | None = None,
        material: dict | None = None) -> Object:
    return Object(
        id=oid,
        class_name=cls,
        supertype=supertype,
        domain_state={},
        space={"position": [0.0, 0.0]},
        kinematics={"velocity": [1.0, 0.0]},
        material=material if material is not None else {"rigid": True},
        affordances=affordances if affordances is not None else ["can_move"],
        relations=relations or {},
        trajectory=[],
    )


def _car_gate() -> dict[str, Object]:
    return {
        "car_1": _mk("car_1", "car", relations={"approaches": ["gate_1"]}),
        "gate_1": _mk("gate_1", "gate", affordances=["can_block"]),
    }


class EngineRuntimeInductionTests(unittest.TestCase):
    def _engine(self, book: ObjectBook, memory: MemorySystem, **cfg_kwargs):
        config = EngineConfig(
            horizon=2,
            max_projections=200,
            enable_inductive_generalisation=True,
            **cfg_kwargs,
        )
        return ThoughtEngine(AV_PROFILE, memory, config, book=book)

    def test_engine_runtime_induction_records_and_trace(self) -> None:
        book = ObjectBook()
        memory = MemorySystem()
        trace = self._engine(book, memory).decide(
            make_av_world(), AV_PROFILE, trace_id="rt_1"
        )
        induction = trace["induction"]
        self.assertTrue(induction["enabled"])
        self.assertEqual(induction["inductions_done"], len(induction["records"]))
        self.assertGreaterEqual(induction["inductions_done"], 1)
        record = induction["records"][0]
        self.assertEqual(record["layer_index"], 1)
        self.assertEqual(record["layer"], "deduced")
        self.assertEqual(record["status"], "provisional")
        self.assertTrue(record["has_rule"])
        self.assertIn(record["name"], book.concepts)
        concept = book.concepts[record["name"]]
        self.assertEqual(concept.layer_index, 1)
        self.assertEqual(concept.parent_concept, None)
        self.assertEqual(concept.status, "provisional")

    def test_engine_disabled_makes_no_induction(self) -> None:
        book = ObjectBook()
        engine = ThoughtEngine(
            AV_PROFILE,
            MemorySystem(),
            EngineConfig(horizon=2, max_projections=200),
            book=book,
        )
        trace = engine.decide(make_av_world(), AV_PROFILE, trace_id="rt_off")
        self.assertFalse(trace["induction"]["enabled"])
        self.assertEqual(trace["induction"]["inductions_done"], 0)
        self.assertEqual(trace["induction"]["records"], [])
        self.assertEqual(book.concepts, {})

    def test_engine_budget_and_layer_cap_block_induction(self) -> None:
        book = ObjectBook()
        trace = self._engine(
            book, MemorySystem(), induction_budget_ms=0.0
        ).decide(make_av_world(), AV_PROFILE, trace_id="rt_budget0")
        self.assertEqual(trace["induction"]["inductions_done"], 0)
        self.assertEqual(book.concepts, {})

        book2 = ObjectBook()
        trace2 = self._engine(
            book2, MemorySystem(), max_induction_layers=0
        ).decide(make_av_world(), AV_PROFILE, trace_id="rt_layers0")
        self.assertEqual(trace2["induction"]["inductions_done"], 0)
        self.assertEqual(book2.concepts, {})

    def test_engine_without_book_does_not_crash(self) -> None:
        engine = ThoughtEngine(
            AV_PROFILE,
            MemorySystem(),
            EngineConfig(
                horizon=2,
                max_projections=200,
                enable_inductive_generalisation=True,
            ),
        )
        trace = engine.decide(make_av_world(), AV_PROFILE, trace_id="rt_nobook")
        self.assertEqual(trace["induction"]["inductions_done"], 0)

    def test_engine_deduplicates_repeated_decisions(self) -> None:
        book = ObjectBook()
        engine = self._engine(book, MemorySystem())
        first = engine.decide(make_av_world(), AV_PROFILE, trace_id="rt_d1")
        count = len(book.concepts)
        self.assertEqual(count, 1)
        second = engine.decide(make_av_world(), AV_PROFILE, trace_id="rt_d2")
        self.assertEqual(second["induction"]["inductions_done"], 0)
        self.assertEqual(len(book.concepts), count)
        self.assertGreaterEqual(first["induction"]["inductions_done"], 1)


class LayerCapAndBookTests(unittest.TestCase):
    def test_induce_layer_cap_and_parent_chain(self) -> None:
        objects = _car_gate()
        book = ObjectBook()
        blocked = induce_from_interaction(
            objects, "CAR_GATE", book, max_layers=0
        )
        self.assertFalse(blocked["induced"])
        self.assertEqual(blocked["reason"], "layer_cap")
        self.assertEqual(book.concepts, {})

        layer1 = induce_from_interaction(objects, "CAR_GATE", book, max_layers=3)
        self.assertTrue(layer1["induced"])
        self.assertEqual(layer1["concept"].layer_index, 1)
        layer2 = induce_from_interaction(
            objects, "CAR_GATE", book, max_layers=3,
            parent_concept=layer1["concept"],
        )
        self.assertTrue(layer2["induced"])
        self.assertEqual(layer2["concept"].layer_index, 2)
        self.assertEqual(layer2["concept"].parent_concept, layer1["concept"].name)
        layer3 = induce_from_interaction(
            objects, "CAR_GATE", book, max_layers=3,
            parent_concept=layer2["concept"],
        )
        self.assertTrue(layer3["induced"])
        self.assertEqual(layer3["concept"].layer_index, 3)
        layer4 = induce_from_interaction(
            objects, "CAR_GATE", book, max_layers=3,
            parent_concept=layer3["concept"],
        )
        self.assertFalse(layer4["induced"])
        self.assertEqual(layer4["reason"], "layer_cap")

    def test_deduce_from_enforces_layer_cap(self) -> None:
        book = ObjectBook()
        ball = _mk("ball_1", "ball", relations={"collision_course": ["wall_1"]})
        wall = _mk("wall_1", "wall", affordances=["can_block"])
        taught = teach_instance(
            {"ball_1": ball, "wall_1": wall}, "COLLISION", book
        )
        layer2 = deduce_from(
            taught["deduced"],
            {"car_1": _mk("car_1", "car"), "barrier_1": _mk("barrier_1", "barrier")},
            book,
            label="COLLISION",
        )
        layer3 = deduce_from(
            layer2,
            {"bike_1": _mk("bike_1", "bike"), "fence_1": _mk("fence_1", "fence")},
            book,
            label="COLLISION",
        )
        self.assertEqual(layer3.layer_index, 3)
        with self.assertRaises(ValueError):
            deduce_from(
                layer3,
                {"a": _mk("a", "a"), "b": _mk("b", "b")},
                book,
                label="COLLISION",
            )

    def test_existing_human_concept_not_overwritten_and_repeats_reused(self) -> None:
        book = ObjectBook()
        human = Concept(
            name="CAR_GATE", status="active", human_rule="human", layer_index=0
        )
        book.add(human)
        first = induce_from_interaction(_car_gate(), "CAR_GATE", book)
        self.assertTrue(first["induced"])
        self.assertNotEqual(first["concept"].name, "CAR_GATE")
        self.assertEqual(book.concepts["CAR_GATE"].status, "active")
        self.assertEqual(book.concepts["CAR_GATE"].human_rule, "human")
        second = induce_from_interaction(_car_gate(), "CAR_GATE", book)
        self.assertFalse(second["induced"])
        self.assertEqual(second["reason"], "already_exists")
        self.assertIs(second["concept"], first["concept"])
        self.assertEqual(len(book.concepts), 2)


class CompiledRuleTests(unittest.TestCase):
    def test_single_instance_relation_compiled_to_role(self) -> None:
        book = ObjectBook()
        result = induce_from_interaction(_car_gate(), "CAR_GATE", book)
        spec = result["concept"].recognizer_spec
        relation_preds = [p for p in spec["when"] if p["op"] == "relation"]
        self.assertEqual(relation_preds[0]["args"], ["obj_1", "approaches", "obj_2"])

        good_a = _mk("truck_1", "truck", relations={"approaches": ["gate_2"]})
        good_b = _mk("gate_2", "gate", affordances=["can_block"])
        self.assertTrue(
            match_concept_against_objects(
                spec, {"obj_1": good_a, "obj_2": good_b}, book
            )
        )
        wrong_a = _mk("truck_1", "truck", relations={"approaches": ["other"]})
        self.assertFalse(
            match_concept_against_objects(
                spec, {"obj_1": wrong_a, "obj_2": good_b}, book
            )
        )
        no_rel_a = _mk("truck_1", "truck")
        self.assertFalse(
            match_concept_against_objects(
                spec, {"obj_1": no_rel_a, "obj_2": good_b}, book
            )
        )

    def test_multi_positive_relation_preserved_across_object_ids(self) -> None:
        i1 = extract_instance_descriptor(
            "i1",
            {
                "ball_1": _mk("ball_1", "ball", relations={"collision_course": ["wall_1"]}),
                "wall_1": _mk("wall_1", "wall", affordances=["can_block"]),
            },
            [0, 1],
            "COLLISION",
        )
        i2 = extract_instance_descriptor(
            "i2",
            {
                "car_1": _mk("car_1", "car", relations={"collision_course": ["barrier_1"]}),
                "barrier_1": _mk("barrier_1", "barrier", affordances=["can_block"]),
            },
            [0, 1],
            "COLLISION",
        )
        concept = generalise_from_multiple([i1, i2], label="COLLISION")
        self.assertIn("collision_course", concept.human_rule)
        self.assertIn(
            {"op": "relation", "args": ["obj_1", "collision_course", "obj_2"]},
            concept.recognizer_spec["when"],
        )
        base = {"obj_2": _mk("gate_1", "gate", affordances=["can_block"])}
        no_rel = {"obj_1": _mk("truck_1", "truck"), **base}
        self.assertFalse(
            match_concept_against_objects(concept.recognizer_spec, no_rel)
        )
        has_rel = {
            "obj_1": _mk(
                "truck_1", "truck",
                relations={"collision_course": ["gate_1"]},
            ),
            **base,
        }
        self.assertTrue(
            match_concept_against_objects(concept.recognizer_spec, has_rel)
        )

    def test_multi_supertype_roles_match_independently(self) -> None:
        car = _mk("car_1", "car", supertype="rigid_body", relations={"approaches": ["ped_1"]})
        ped = _mk("ped_1", "pedestrian", supertype="agent")
        inst = extract_instance_descriptor("i", {"car_1": car, "ped_1": ped}, [0], "CAR_PED")
        concept = generalise_from_multiple([inst], label="CAR_PED")
        self.assertIn("obj_1 has supertype 'rigid_body'", concept.human_rule)
        self.assertIn("obj_2 has supertype 'agent'", concept.human_rule)
        car2 = _mk("car_2", "car", supertype="rigid_body", relations={"approaches": ["ped_2"]})
        ped2 = _mk("ped_2", "pedestrian", supertype="agent")
        self.assertTrue(
            match_concept_against_objects(
                concept.recognizer_spec, {"obj_1": car2, "obj_2": ped2}
            )
        )
        wrong_ped = _mk("ped_2", "pedestrian", supertype="rigid_body")
        self.assertFalse(
            match_concept_against_objects(
                concept.recognizer_spec, {"obj_1": car2, "obj_2": wrong_ped}
            )
        )

    def test_negative_refinement_compiled_and_enforced(self) -> None:
        pos = extract_instance_descriptor(
            "p",
            {
                "ball_1": _mk("ball_1", "ball"),
                "wall_1": _mk("wall_1", "wall", affordances=["can_block"]),
            },
            [0],
            "HIT",
        )
        neg = extract_instance_descriptor(
            "n",
            {
                "ball_1": _mk("ball_1", "ball", material={"rigid": True, "bouncy": True}),
                "wall_1": _mk("wall_1", "wall", affordances=["can_block"]),
            },
            [0],
            "HIT",
        )
        concept = generalise_from_multiple([pos], negatives=[neg], label="HIT")
        self.assertIn("must_not", concept.recognizer_spec)
        ok = {
            "obj_1": _mk("ball_2", "ball"),
            "obj_2": _mk("wall_2", "wall", affordances=["can_block"]),
        }
        self.assertTrue(
            match_concept_against_objects(concept.recognizer_spec, ok)
        )
        bouncy = {
            "obj_1": _mk("ball_2", "ball", material={"rigid": True, "bouncy": True}),
            "obj_2": _mk("wall_2", "wall", affordances=["can_block"]),
        }
        self.assertFalse(
            match_concept_against_objects(concept.recognizer_spec, bouncy)
        )


    def test_negative_refinement_handles_differing_material_value(self) -> None:
        pos = extract_instance_descriptor(
            "p",
            {
                "ball_1": _mk("ball_1", "ball", material={"rigid": True}),
                "wall_1": _mk("wall_1", "wall", affordances=["can_block"]),
            },
            [0],
            "HIT",
        )
        neg = extract_instance_descriptor(
            "n",
            {
                "ball_1": _mk("ball_1", "ball", material={"rigid": False}),
                "wall_1": _mk("wall_1", "wall", affordances=["can_block"]),
            },
            [0],
            "HIT",
        )
        concept = generalise_from_multiple([pos], negatives=[neg], label="HIT")
        self.assertIn(
            {"op": "has_property", "args": ["obj_1.material.rigid", False]},
            concept.recognizer_spec["must_not"],
        )
        good = {
            "obj_1": _mk("ball_2", "ball", material={"rigid": True}),
            "obj_2": _mk("wall_2", "wall", affordances=["can_block"]),
        }
        bad = {
            "obj_1": _mk("ball_2", "ball", material={"rigid": False}),
            "obj_2": _mk("wall_2", "wall", affordances=["can_block"]),
        }
        self.assertTrue(
            match_concept_against_objects(concept.recognizer_spec, good)
        )
        self.assertFalse(
            match_concept_against_objects(concept.recognizer_spec, bad)
        )

    def test_multi_target_relation_requires_all_targets(self) -> None:
        a = _mk("a", "truck", relations={"links": ["b", "c"]})
        b = _mk("b", "crate")
        c = _mk("c", "post")
        inst = extract_instance_descriptor(
            "i", {"a": a, "b": b, "c": c}, [0], "LINKED"
        )
        concept = generalise_from_multiple([inst], label="LINKED")
        rel_preds = [
            p for p in concept.recognizer_spec["when"] if p["op"] == "relation"
        ]
        self.assertEqual(
            rel_preds,
            [
                {"op": "relation", "args": ["obj_1", "links", "obj_2"]},
                {"op": "relation", "args": ["obj_1", "links", "obj_3"]},
            ],
        )
        good = {
            "obj_1": _mk("x", "truck", relations={"links": ["b2", "c2"]}),
            "obj_2": _mk("b2", "crate"),
            "obj_3": _mk("c2", "post"),
        }
        partial = {
            "obj_1": _mk("x", "truck", relations={"links": ["b2"]}),
            "obj_2": _mk("b2", "crate"),
            "obj_3": _mk("c2", "post"),
        }
        self.assertTrue(
            match_concept_against_objects(concept.recognizer_spec, good)
        )
        self.assertFalse(
            match_concept_against_objects(concept.recognizer_spec, partial)
        )
        # The textual rule must enforce the same all-targets semantics.
        text_concept = copy.copy(concept)
        text_concept.name = "LINKED_TEXT"
        text_concept.recognizer_spec = None
        book = ObjectBook()
        self.assertTrue(evaluate_concept_chain(text_concept, good, book)[0])
        self.assertFalse(evaluate_concept_chain(text_concept, partial, book)[0])

    def test_trajectory_enforced_when_positives_have_trajectories(self) -> None:
        traj = [{"t": 0.0}, {"t": 0.1}]
        a = _mk("a", "ball", relations={"approaches": ["b"]})
        a.trajectory = list(traj)
        b = _mk("b", "wall", affordances=["can_block"])
        b.trajectory = list(traj)
        inst = extract_instance_descriptor(
            "i", {"a": a, "b": b}, [0, 1], "HIT"
        )
        concept = generalise_from_multiple([inst], label="HIT")
        self.assertIn("trajectory has at least 2 points", concept.human_rule)
        self.assertEqual(
            [p for p in concept.recognizer_spec["when"] if p["op"] == "trajectory"],
            [
                {"op": "trajectory", "args": ["obj_1", 2]},
                {"op": "trajectory", "args": ["obj_2", 2]},
            ],
        )
        with_traj = {
            "obj_1": _mk("x", "ball", relations={"approaches": ["y"]}),
            "obj_2": _mk("y", "wall", affordances=["can_block"]),
        }
        with_traj["obj_1"].trajectory = list(traj)
        with_traj["obj_2"].trajectory = list(traj)
        without_traj = {
            "obj_1": _mk("x", "ball", relations={"approaches": ["y"]}),
            "obj_2": _mk("y", "wall", affordances=["can_block"]),
        }
        self.assertTrue(
            match_concept_against_objects(concept.recognizer_spec, with_traj)
        )
        self.assertFalse(
            match_concept_against_objects(
                concept.recognizer_spec, without_traj
            )
        )
        # A trajectory-less positive set keeps the legacy (untimed) rule.
        plain = extract_instance_descriptor(
            "p",
            {
                "a": _mk("a", "ball", relations={"approaches": ["b"]}),
                "b": _mk("b", "wall", affordances=["can_block"]),
            },
            [0, 1],
            "HIT",
        )
        plain_concept = generalise_from_multiple([plain], label="HIT")
        self.assertNotIn("trajectory has at least", plain_concept.human_rule)
        self.assertFalse(
            [p for p in plain_concept.recognizer_spec["when"] if p["op"] == "trajectory"]
        )


class ChainAndUnruledTests(unittest.TestCase):
    def test_taught_chain_matches_and_pulls_parent_trace(self) -> None:
        book = ObjectBook()
        ball = _mk("ball_1", "ball", relations={"collision_course": ["wall_1"]})
        wall = _mk("wall_1", "wall", affordances=["can_block"])
        taught = teach_instance(
            {"ball_1": ball, "wall_1": wall}, "COLLISION", book, steps=[0, 1]
        )
        matched, chain = evaluate_concept_chain(
            taught["human"], {"obj_1": ball, "obj_2": wall}, book
        )
        self.assertTrue(matched)
        matched_l1, chain_l1 = evaluate_concept_chain(
            taught["deduced"], {"obj_1": ball, "obj_2": wall}, book
        )
        self.assertTrue(matched_l1)
        self.assertEqual(chain_l1, ["COLLISION::L1", "COLLISION"])
        car = _mk("car_1", "car", relations={"collision_course": ["barrier_1"]})
        barrier = _mk("barrier_1", "barrier", affordances=["can_block"])
        layer2 = deduce_from(
            taught["deduced"],
            {"car_1": car, "barrier_1": barrier},
            book,
            label="COLLISION",
            steps=[0, 1],
        )
        matched_l2, chain_l2 = evaluate_concept_chain(
            layer2, {"obj_1": car, "obj_2": barrier}, book
        )
        self.assertTrue(matched_l2)
        self.assertEqual(
            chain_l2, ["COLLISION::L2", "COLLISION::L1", "COLLISION"]
        )
        self.assertEqual(
            layer2.concept_chain,
            ["COLLISION", "COLLISION", "COLLISION"],
        )

    def test_unruled_concept_logged_and_neutral_parent(self) -> None:
        memory = MemorySystem()
        unruled = Concept(name="UNRULED", status="provisional", layer="deduced",
                          layer_index=1)
        discrepancy_id = log_unruled_concept(
            memory, unruled, "diag", decision_trace_id="tr_u", objects_involved=["a"]
        )
        self.assertIsNotNone(discrepancy_id)
        record = memory.discrepancies.entries[-1]
        self.assertEqual(record.kind, "unruled_concept")
        self.assertEqual(record.severity, "info")
        self.assertEqual(record.id, discrepancy_id)
        self.assertFalse(evaluate_concept_chain(unruled, {}, ObjectBook())[0])

        book = ObjectBook()
        book.add(unruled)
        child = Concept(
            name="CHILD",
            status="provisional",
            layer="deduced",
            layer_index=2,
            parent_concept="UNRULED",
            recognizer_spec={
                "op": "rule",
                "roles": ["obj_1"],
                "when": [
                    {"op": "has_property", "args": ["obj_1.supertype", "rigid_body"]}
                ],
                "must_not": [],
            },
        )
        book.add(child)
        obj = _mk("o", "thing", supertype="rigid_body")
        matched, trace = evaluate_concept_chain(child, {"obj_1": obj}, book)
        self.assertTrue(matched)
        self.assertEqual(trace, ["CHILD", "UNRULED"])

    def test_composition_and_or_evaluation(self) -> None:
        book = ObjectBook()
        rigid_spec = {
            "op": "rule",
            "roles": ["obj_1"],
            "when": [{"op": "has_property", "args": ["obj_1.supertype", "rigid_body"]}],
            "must_not": [],
        }
        agent_spec = {
            "op": "rule",
            "roles": ["obj_1"],
            "when": [{"op": "has_property", "args": ["obj_1.supertype", "agent"]}],
            "must_not": [],
        }
        book.add(Concept(name="RIGID", status="active", recognizer_spec=rigid_spec))
        book.add(Concept(name="AGENT", status="active", recognizer_spec=agent_spec))
        obj = _mk("o", "thing", supertype="rigid_body")
        and_concept = Concept(
            name="RIGID_AND_AGENT",
            composition={"operator": "AND", "bases": ["RIGID", "AGENT"]},
        )
        or_concept = Concept(
            name="RIGID_OR_AGENT",
            composition={"operator": "OR", "bases": ["RIGID", "AGENT"]},
        )
        book.add(and_concept)
        book.add(or_concept)
        self.assertFalse(
            evaluate_concept_chain(and_concept, {"obj_1": obj}, book)[0]
        )
        self.assertTrue(
            evaluate_concept_chain(or_concept, {"obj_1": obj}, book)[0]
        )

    def test_composition_role_map_evaluation(self) -> None:
        book = ObjectBook()
        approaches = Concept(
            name="APPROACHES",
            status="active",
            recognizer_spec={
                "op": "rule",
                "roles": ["obj_1", "obj_2"],
                "when": [
                    {"op": "relation", "args": ["obj_1", "approaches", "obj_2"]}
                ],
                "must_not": [],
            },
        )
        blocks = Concept(
            name="BLOCKS",
            status="active",
            recognizer_spec={
                "op": "rule",
                "roles": ["obj_1", "obj_2"],
                "when": [
                    {"op": "relation", "args": ["obj_1", "blocks", "obj_2"]}
                ],
                "must_not": [],
            },
        )
        book.add(approaches)
        book.add(blocks)
        composed = Concept(
            name="STOPS_AT",
            status="provisional",
            composition={
                "operator": "AND",
                "bases": ["APPROACHES", "BLOCKS"],
                "parameters": {
                    "role_map": {
                        "APPROACHES": {"obj_1": "obj_1", "obj_2": "obj_2"},
                        "BLOCKS": {"obj_1": "obj_3", "obj_2": "obj_2"},
                    }
                },
            },
        )
        book.add(composed)
        car = _mk("car_1", "car", relations={"approaches": ["int_1"]})
        junction = _mk("int_1", "intersection")
        pedestrian = _mk(
            "ped_1", "pedestrian", relations={"blocks": ["int_1"]}
        )
        bound = {"obj_1": car, "obj_2": junction, "obj_3": pedestrian}
        matched, trace = evaluate_concept_chain(composed, bound, book)
        self.assertTrue(matched)
        self.assertEqual(
            trace,
            ["STOPS_AT", "APPROACHES", "BLOCKS"],
        )
        pedestrian.relations = {}
        self.assertFalse(
            evaluate_concept_chain(composed, bound, book)[0]
        )
        self.assertFalse(
            evaluate_concept_chain(
                composed,
                {"obj_1": car, "obj_2": junction},
                book,
            )[0]
        )

    def test_induce_unruled_logged_not_acted_upon(self) -> None:
        book = ObjectBook()
        memory = MemorySystem()
        result = induce_from_interaction(
            {}, "EMPTY", book, memory=memory, domain="diag"
        )
        self.assertTrue(result["induced"])
        self.assertFalse(result["has_rule"])
        self.assertTrue(result["logged_unruled"])
        self.assertIsNotNone(result["discrepancy_id"])
        self.assertEqual(result["concept"].status, "provisional")
        self.assertEqual(
            memory.discrepancies.entries[-1].kind, "unruled_concept"
        )
        self.assertFalse(
            evaluate_concept_chain(result["concept"], {}, book)[0]
        )


    def test_chain_reaches_layer3_within_default_cap(self) -> None:
        book = ObjectBook()
        root = Concept(
            name="ROOT",
            status="active",
            layer="human",
            layer_index=0,
            recognizer_spec={
                "op": "rule",
                "roles": ["obj_1"],
                "when": [
                    {
                        "op": "has_property",
                        "args": ["obj_1.supertype", "rigid_body"],
                    }
                ],
                "must_not": [],
            },
        )
        book.add(root)
        parent_name = "ROOT"
        for index in (1, 2, 3):
            child = Concept(
                name=f"ROOT::L{index}",
                status="provisional",
                layer="deduced",
                layer_index=index,
                parent_concept=parent_name,
                concept_chain=["ROOT"] * (index + 1),
            )
            book.add(child)
            parent_name = child.name
        leaf = book.concepts["ROOT::L3"]
        obj = _mk("o", "thing", supertype="rigid_body")
        matched, trace = evaluate_concept_chain(leaf, {"obj_1": obj}, book)
        self.assertTrue(matched)
        self.assertEqual(trace, ["ROOT::L3", "ROOT::L2", "ROOT::L1", "ROOT"])
        self.assertFalse(
            evaluate_concept_chain(
                leaf, {"obj_1": obj}, book, max_layers=2
            )[0]
        )

    def test_teach_instance_rejects_duplicate_label(self) -> None:
        book = ObjectBook()
        ball = _mk("ball_1", "ball", relations={"collision_course": ["wall_1"]})
        wall = _mk("wall_1", "wall", affordances=["can_block"])
        objects = {"ball_1": ball, "wall_1": wall}
        teach_instance(objects, "COLLISION", book, steps=[0, 1])
        with self.assertRaises(TeacherError):
            teach_instance(objects, "COLLISION", book, steps=[0, 1])
        self.assertEqual(book.concepts["COLLISION"].status, "active")
        self.assertEqual(book.concepts["COLLISION"].layer_index, 0)


if __name__ == "__main__":
    unittest.main()

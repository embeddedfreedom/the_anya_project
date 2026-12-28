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
"""Tests for AVProfile geometric relations and bidirectional Thought deductions."""

from __future__ import annotations

import unittest

from core.book import Concept, ObjectBook
from core.engine import EngineConfig, ThoughtEngine
from core.memory import MemorySystem
from core.object import Object
from core.teacher import teach_instance
from domains.av import PROFILE, make_world


def _make_intersection(oid: str = "intersection_1", x: float = 10.0) -> Object:
    return Object(
        id=oid,
        class_name="intersection",
        supertype="rigid_body",
        domain_state={"size": "medium"},
        space={"position": (x, 0.0)},
        kinematics={"velocity": (0.0, 0.0)},
        material={"rigid": True, "deformable": False},
        affordances=["can_block"],
        relations={},
    )


def _build_stops_at_book() -> tuple[ObjectBook, Concept]:
    book = ObjectBook()
    car = Object(
        id="car_teach",
        class_name="car",
        supertype="rigid_body",
        domain_state={},
        space={"position": (-8.0, 0.0)},
        kinematics={"velocity": (5.0, 0.0)},
        material={"rigid": True, "deformable": False},
        affordances=["can_move", "can_collide"],
        relations={"approaches": ["intersection_teach"]},
    )
    inter = _make_intersection("intersection_teach", x=10.0)
    ped = Object(
        id="ped_teach",
        class_name="pedestrian",
        supertype="rigid_body",
        domain_state={},
        space={"position": (10.0, 3.5)},
        kinematics={"velocity": (0.0, 0.0)},
        material={"rigid": True, "deformable": False},
        affordances=["can_move"],
        relations={"blocks": ["intersection_teach"]},
    )
    a_ded = teach_instance(
        {"car_teach": car, "intersection_teach": inter},
        label="APPROACHES",
        book=book,
        steps=[0, 1, 2],
    )["deduced"]
    b_ded = teach_instance(
        {"ped_teach": ped, "intersection_teach": inter},
        label="BLOCKS",
        book=book,
        steps=[0, 1, 2],
    )["deduced"]
    composed = Concept(
        name="STOPS_AT",
        version=1,
        status="provisional",
        source="composed",
        class_type="object",
        supertype="rigid_body",
        subtypes=["car", "intersection", "pedestrian"],
        object_slots=3,
        temporal_horizon=3,
        generalized_from=["car_teach", "ped_teach", "intersection_teach"],
        proposed_by="composition",
        layer_index=0,
        parent_concept=None,
        concept_chain=[a_ded.name, b_ded.name, "STOPS_AT"],
        layer="composed",
        human_rule=None,
        recognizer_spec=None,
        composition={
            "operator": "AND",
            "bases": [a_ded.name, b_ded.name],
            "parameters": {
                "shared_object": "obj_2",
                "role_map": {
                    a_ded.name: {"obj_1": "obj_1", "obj_2": "obj_2"},
                    b_ded.name: {"obj_1": "obj_3", "obj_2": "obj_2"},
                },
            },
        },
        allowed_actions=[],
        min_confidence=0.5,
        distance_threshold=0.3,
    )
    book.add(composed)
    return book, composed


class TestAVThoughtDeductions(unittest.TestCase):
    def test_derive_relations_from_geometry(self) -> None:
        world = make_world(
            vehicles=[
                {"id": "ego", "position": [-10.0, 0.0], "velocity": [8.0, 0.0]},
            ],
            pedestrians=[
                {"id": "ped_1", "position": [10.0, 3.5]},
            ],
            traffic_lights=[],
        )
        world.objects["intersection_1"] = _make_intersection(x=10.0)

        PROFILE.derive_relations(world)
        self.assertIn("intersection_1", world.objects["ego"].relations.get("approaches", []))
        self.assertIn("intersection_1", world.objects["ped_1"].relations.get("blocks", []))
        self.assertNotIn("hits", world.objects["ego"].relations)

        # Once ego drives past the intersection, 'approaches' is recomputed away.
        world.objects["ego"].space["position"] = (20.0, 0.0)
        PROFILE.derive_relations(world)
        self.assertNotIn("approaches", world.objects["ego"].relations)

        # Move pedestrian far away: 'blocks' disappears too.
        world.objects["ped_1"].space["position"] = (10.0, 20.0)
        PROFILE.derive_relations(world)
        self.assertNotIn("blocks", world.objects["ped_1"].relations)

    def test_derive_relations_detects_hits(self) -> None:
        world = make_world(
            vehicles=[
                {"id": "ego", "position": [0.0, 0.0], "velocity": [5.0, 0.0]},
                {"id": "lead", "position": [1.0, 0.0], "velocity": [0.0, 0.0]},
            ],
            pedestrians=[],
            traffic_lights=[],
        )
        PROFILE.derive_relations(world)
        self.assertIn("lead", world.objects["ego"].relations.get("hits", []))

    def test_thought_engine_evaluates_stops_at_provisional_then_active(self) -> None:
        book, stops_at = _build_stops_at_book()
        world = make_world(
            vehicles=[
                {"id": "ego", "position": [-20.0, 0.0], "velocity": [8.0, 0.0]},
            ],
            pedestrians=[
                {"id": "ped_1", "position": [10.0, 3.5]},
            ],
            traffic_lights=[
                {"id": "tl_1", "position": [8.0, 0.0], "state": "green"},
            ],
        )
        world.objects["intersection_1"] = _make_intersection(x=10.0)

        config = EngineConfig(
            horizon=1,
            enable_thought_deductions=True,
            max_deduction_passes=2,
            max_deduction_layers=3,
        )
        engine = ThoughtEngine(PROFILE, MemorySystem(), config, book=book)

        # Provisional: STOPS_AT fires inside Thought Copies, but no world effect.
        trace_prov = engine.decide(world, PROFILE, trace_id="av_prov")
        self.assertTrue(trace_prov["deductions"]["enabled"])
        self.assertEqual(trace_prov["deductions"]["effects_applied"], 0)
        self.assertTrue(
            any(
                r["concept"] == "STOPS_AT"
                and r["objects"] == {
                    "obj_1": "ego",
                    "obj_2": "intersection_1",
                    "obj_3": "ped_1",
                }
                for r in trace_prov["deductions"]["records"]
            )
        )
        # Real world remains completely untouched.
        self.assertEqual(world.objects["ego"].kinematics["velocity"], (8.0, 0.0))
        self.assertEqual(world.objects["ego"].relations, {})

        # Human promotes STOPS_AT -> active effect stops ego inside Thought Copy.
        book.promote(stops_at.name, author="human")
        trace_active = engine.decide(world, PROFILE, trace_id="av_active")
        self.assertGreater(trace_active["deductions"]["effects_applied"], 0)
        self.assertTrue(
            any(
                r["concept"] == "STOPS_AT" and r["effect_applied"] is True
                for r in trace_active["deductions"]["records"]
            )
        )
        # Real world is still untouched.
        self.assertEqual(world.objects["ego"].kinematics["velocity"], (8.0, 0.0))
        self.assertEqual(world.deductions, [])

    def test_av_collision_effect_sets_impact_stopped_and_hard_violation(self) -> None:
        world = make_world(
            vehicles=[
                {"id": "ego", "position": [0.0, 0.0], "velocity": [6.0, 0.0]},
                {"id": "lead", "position": [1.5, 0.0], "velocity": [0.0, 0.0]},
            ],
            pedestrians=[],
            traffic_lights=[],
        )
        changed = PROFILE.apply_deduction_effect(
            world,
            {"concept": "COLLISION::L1", "objects": {"obj_1": "ego", "obj_2": "lead"}},
        )
        self.assertTrue(changed)
        self.assertEqual(world.objects["ego"].kinematics["velocity"], (0.0, 0.0))
        self.assertEqual(world.objects["ego"].domain_state["status"], "impact_stopped")
        self.assertIn("lead", world.objects["ego"].relations["impacted"])

        res = PROFILE.evaluate_candidate(world, {"action": "move"}, "normal")
        self.assertFalse(res["feasible"])
        self.assertTrue(any("deduced collision" in v for v in res["hard_violations"]))


if __name__ == "__main__":
    unittest.main()

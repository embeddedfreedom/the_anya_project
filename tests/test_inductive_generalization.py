#!/usr/bin/env python3
# Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
#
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
"""Unit tests for inductive generalisation (multi-object, spatiotemporal)."""

from __future__ import annotations

import sys
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.book import Concept, ObjectBook
from core.generalize import (
    _promote_to_supertype,
    extract_object_descriptor,
    generalise_instance,
    refine_concept,
)
from core.object import Object
from core.teacher import teach_instance


def _make_obj(oid: str, class_name: str, supertype: str | None = None,
              rigid: bool = True, velocity: float = 0.0,
              relations: dict | None = None) -> Object:
    return Object(
        id=oid,
        class_name=class_name,
        supertype=supertype,
        domain_state={},
        space={"position": [0.0, 0.0]},
        kinematics={"velocity": [velocity, 0.0]},
        material={"rigid": rigid, "deformable": False},
        affordances=["can_move"] if rigid else [],
        relations=relations or {},
        trajectory=[],
    )


class TestObjectDescriptor(unittest.TestCase):
    def test_extract_descriptor(self):
        obj = _make_obj("o1", "ball", supertype="rigid_body", rigid=True,
                        velocity=2.0, relations={"collision_course": ["o2"]})
        desc = extract_object_descriptor(obj)
        self.assertEqual(desc["class_name"], "ball")
        self.assertEqual(desc["supertype"], "rigid_body")
        self.assertEqual(desc["material"]["rigid"], True)
        self.assertEqual(desc["relations"]["collision_course"], ["o2"])


class TestSupertypePromotion(unittest.TestCase):
    def test_same_class_returns_that_class(self):
        self.assertEqual(_promote_to_supertype(["ball", "ball"]), "ball")

    def test_different_classes_fallback_to_object(self):
        self.assertEqual(_promote_to_supertype(["ball", "wall"]), "object")

    def test_shared_explicit_supertype(self):
        self.assertEqual(
            _promote_to_supertype(["ball", "wall"],
                                  ["rigid_body", "rigid_body"]),
            "rigid_body"
        )

    def test_empty_returns_object(self):
        self.assertEqual(_promote_to_supertype([]), "object")


class TestGeneraliseInstance(unittest.TestCase):
    def test_two_objects_produces_two_slots(self):
        ball = _make_obj("ball_1", "ball", supertype="rigid_body",
                         velocity=2.0, relations={"collision_course": ["wall_1"]})
        wall = _make_obj("wall_1", "wall", supertype="rigid_body",
                         velocity=0.0)
        concept = generalise_instance(
            objects={"ball_1": ball, "wall_1": wall},
            label="sanction",
            steps=[0, 1, 2],
        )
        self.assertEqual(concept.name, "sanction")
        self.assertEqual(concept.status, "provisional")
        self.assertEqual(concept.object_slots, 2)
        self.assertEqual(concept.temporal_horizon, 3)
        self.assertEqual(concept.supertype, "rigid_body")
        self.assertEqual(concept.subtypes, ["ball", "wall"])
        self.assertEqual(concept.generalized_from, ["ball_1", "wall_1"])
        self.assertEqual(concept.proposed_by, "induction")
        self.assertIn("obj_1", concept.human_rule)
        self.assertIn("obj_2", concept.human_rule)
        self.assertIn("collision_course", concept.human_rule)
        self.assertIn("then concept = sanction", concept.human_rule)

    def test_single_object_produces_one_slot(self):
        obj = _make_obj("o1", "ball", supertype="rigid_body")
        concept = generalise_instance(
            objects={"o1": obj},
            label="moving",
            steps=None,
        )
        self.assertEqual(concept.object_slots, 1)
        self.assertEqual(concept.temporal_horizon, 1)

    def test_three_objects_produces_three_slots(self):
        o1 = _make_obj("o1", "ball", supertype="rigid_body",
                       velocity=2.0, relations={"collision_course": ["o2"]})
        o2 = _make_obj("o2", "wall", supertype="rigid_body", velocity=0.0)
        o3 = _make_obj("o3", "floor", supertype="rigid_body", velocity=0.0)
        concept = generalise_instance(
            objects={"o1": o1, "o2": o2, "o3": o3},
            label="impact",
            steps=[0, 1],
        )
        self.assertEqual(concept.object_slots, 3)
        self.assertEqual(concept.temporal_horizon, 2)
        self.assertIn("obj_3", concept.human_rule)


class TestRefineConcept(unittest.TestCase):
    def test_correction_retires_concept(self):
        concept = Concept(
            name="sanction", version=1, status="provisional",
            proposed_by="induction", human_rule="when obj_1 hits obj_2 then concept = sanction",
        )
        corrected = refine_concept(
            concept,
            correction="this is collision, not sanction",
            new_label="collision",
        )
        self.assertEqual(corrected.name, "collision")
        self.assertEqual(corrected.status, "retired")
        self.assertEqual(corrected.version, 2)
        self.assertEqual(len(corrected.version_history), 1)
        self.assertIn("correction", corrected.version_history[0]["change_type"])

    def test_correction_adds_restriction(self):
        concept = Concept(
            name="sanction", version=1, status="provisional",
            proposed_by="induction", human_rule="when obj_1 hits obj_2 then concept = sanction",
        )
        corrected = refine_concept(
            concept,
            correction="restrict to economic context",
        )
        self.assertEqual(corrected.status, "provisional")
        self.assertIn("economic context", corrected.human_rule)


class TestTeachInstance(unittest.TestCase):
    def test_teach_instance_returns_both_layers(self):
        book = ObjectBook()
        ball = _make_obj("ball_1", "ball", supertype="rigid_body",
                         velocity=2.0, relations={"collision_course": ["wall_1"]})
        wall = _make_obj("wall_1", "wall", supertype="rigid_body", velocity=0.0)

        result = teach_instance(
            objects={"ball_1": ball, "wall_1": wall},
            label="COLLISION",
            book=book,
            steps=[0, 1, 2],
        )

        self.assertIn("human", result)
        self.assertIn("deduced", result)
        human = result["human"]
        deduced = result["deduced"]

        # Layer 0: human rule is active
        self.assertEqual(human.status, "active")
        self.assertEqual(human.layer_index, 0)
        self.assertEqual(human.layer, "human")

        # Layer 1: ANYA deduction is provisional
        self.assertEqual(deduced.status, "provisional")
        self.assertEqual(deduced.layer_index, 1)
        self.assertEqual(deduced.layer, "deduced")
        self.assertEqual(deduced.parent_concept, "COLLISION")

        # Both stored in book
        self.assertIn("COLLISION", book.concepts)
        self.assertIn("COLLISION::L1", book.concepts)


if __name__ == "__main__":
    unittest.main()

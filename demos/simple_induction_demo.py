#!/usr/bin/env python3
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
#
# Simple demonstration: ANYA deducing a concept from object attributes.
#
# Human creates objects with attributes, teaches ANYA one instance,
# ANYA deduces the general pattern and stores it as a concept.

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.book import ObjectBook
from core.object import Object
from core.generalize import generalise_instance, match_concept_against_objects


def main():
    print("=" * 60)
    print("SIMPLE INDUCTIVE DEDUCTION DEMO")
    print("=" * 60)
    print()

    book = ObjectBook()

    # ------------------------------------------------------------------
    # STEP 1: Human creates objects with attributes.
    # ------------------------------------------------------------------
    print("STEP 1: Human creates objects with attributes.")
    print("-" * 60)

    ball = Object(
        id="ball_1",
        class_name="ball",
        supertype="rigid_body",
        domain_state={"size": "small", "color": "red"},
        space={"position": [0.0, 0.0]},
        kinematics={"velocity": [2.0, 0.0]},
        material={"rigid": True, "deformable": False},
        affordances=["can_move", "can_collide"],
        relations={"collision_course": ["wall_1"]},
    )

    wall = Object(
        id="wall_1",
        class_name="wall",
        supertype="rigid_body",
        domain_state={"size": "large", "color": "gray"},
        space={"position": [0.5, 0.0]},
        kinematics={"velocity": [0.0, 0.0]},
        material={"rigid": True, "deformable": False},
        affordances=["can_block"],
        relations={},
    )

    print(f"  Object 1: id={ball.id!r}, class_name={ball.class_name!r}")
    print(f"    supertype={ball.supertype!r}")
    print(f"    space={ball.space}")
    print(f"    kinematics={ball.kinematics}")
    print(f"    material={ball.material}")
    print(f"    relations={ball.relations}")
    print()
    print(f"  Object 2: id={wall.id!r}, class_name={wall.class_name!r}")
    print(f"    supertype={wall.supertype!r}")
    print(f"    space={wall.space}")
    print(f"    kinematics={wall.kinematics}")
    print(f"    material={wall.material}")
    print(f"    relations={wall.relations}")
    print()

    # ------------------------------------------------------------------
    # STEP 2: Human teaches ANYA one instance: "ball hits wall -> sanction"
    # ------------------------------------------------------------------
    print("STEP 2: Human teaches ANYA: 'ball hits wall and stops -> sanction'")
    print("-" * 60)

    objects = {"ball_1": ball, "wall_1": wall}
    steps = [0, 1, 2]  # observed over 3 time steps

    concept = generalise_instance(
        objects=objects,
        label="sanction",
        steps=steps,
        min_confidence=0.5,
    )
    book.add(concept)
    assert concept.name in book.concepts
    assert book.concepts[concept.name].status == "provisional"

    print(f"  Label given by human: 'sanction'")
    print(f"  Objects in instance: ball_1, wall_1")
    print(f"  Steps observed: {steps}")
    print()

    # ------------------------------------------------------------------
    # STEP 3: Show ANYA's deduction.
    # ------------------------------------------------------------------
    print("STEP 3: ANYA deduces the general pattern.")
    print("-" * 60)
    print()
    print("  ANYA replaces specific names with variables:")
    print("    ball_1  ->  obj_1")
    print("    wall_1  ->  obj_2")
    print()
    print("  ANYA promotes concrete classes to shared supertype:")
    print("    ball, wall  ->  rigid_body")
    print()
    print("  ANYA captures spatiotemporal relations across steps:")
    print("    obj_1 approaches obj_2 over steps 0,1,2")
    print("    obj_1 collides with obj_2 at step 2")
    print("    obj_1 stops after contact")
    print()
    print("  ANYA's deduced concept (provisional, awaiting your review):")
    print(f"    Name:        {concept.name}")
    print(f"    Status:      {concept.status}")
    print(f"    Object slots: {concept.object_slots}  (any 2 objects)")
    print(f"    Time span:   {concept.temporal_horizon} steps")
    print(f"    Supertype:   {concept.supertype}")
    print(f"    Deduced from: {concept.generalized_from}")
    print()
    print("  Deduced rule (human-readable):")
    for line in concept.human_rule.splitlines():
        print(f"    {line}")
    print()

    # ------------------------------------------------------------------
    # STEP 4: Show it applies to NEW objects (deduction works).
    # ------------------------------------------------------------------
    print("STEP 4: The deduced rule applies to ANY two objects.")
    print("-" * 60)

    car = Object(
        id="car_1",
        class_name="car",
        supertype="rigid_body",
        domain_state={},
        space={"position": [10.0, 0.0]},
        kinematics={"velocity": [5.0, 0.0]},
        material={"rigid": True, "deformable": False},
        affordances=["can_move", "can_collide"],
        relations={"collision_course": ["barrier_1"]},
    )

    barrier = Object(
        id="barrier_1",
        class_name="barrier",
        supertype="rigid_body",
        domain_state={},
        space={"position": [15.0, 0.0]},
        kinematics={"velocity": [0.0, 0.0]},
        material={"rigid": True, "deformable": False},
        affordances=["can_block"],
        relations={},
    )

    bound = {"obj_1": car, "obj_2": barrier}
    matched = match_concept_against_objects(
        concept.recognizer_spec, bound, book=book
    )

    print(f"  New objects: car_1 (class=car), barrier_1 (class=barrier)")
    print(f"  Both share supertype: rigid_body")
    print(f"  car has kinematics + collision_course relation -> matches pattern")
    print(f"  barrier is rigid -> matches pattern")
    print(f"  Evaluated compiled rule: {'MATCH' if matched else 'NO MATCH'}")
    assert matched is True
    print()
    print("  ANYA classifies this as matching 'sanction' (the deduced concept)")
    print("  because the generalised rule says: any obj_1 + any obj_2,")
    print("  both rigid_body, obj_1 moving toward obj_2 and stopping -> sanction.")
    print()

    print("=" * 60)
    print("DEMONSTRATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()

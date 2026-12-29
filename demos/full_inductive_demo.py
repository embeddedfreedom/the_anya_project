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
"""
Full inductive generalisation demo.

Shows ANYA learning from MULTIPLE positive examples and NEGATIVE examples:

Positives:
  1. ball hits wall and stops → COLLISION
  2. car hits barrier and stops → COLLISION

Negatives:
  3. ball bounces off wall (doesn't stop) → NOT COLLISION
  4. soft ball hits wall → NOT COLLISION (material value differs)

ANYA performs Least General Generalisation across the positives:
- obj_1 and obj_2 share supertype rigid_body
- obj_1 is moving and can collide
- obj_2 is rigid and can block

Negative refinement adds must_not:
- obj_1.material.bouncy != True  (bouncing objects are not collisions)
- obj_1.material.rigid != False   (non-rigid objects are not collisions)

Result: a generalised concept that matches truck+gate, car+barrier,
ball+wall, but NOT sandbag+debris (sandbag is not rigid), NOT
bouncing_ball+wall (bouncy objects are excluded), and NOT soft_ball+wall
(rigid material value differs). The concept is stored in the ObjectBook as
a provisional proposal awaiting human review.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.book import ObjectBook
from core.generalize import (
    extract_instance_descriptor,
    generalise_from_multiple,
    match_concept_against_objects,
)
from core.object import Object


def make_obj(oid: str, class_name: str, velocity: float = 0.0,
             rigid: bool = True, bouncy: bool = False,
             affordances: list[str] | None = None,
             relations: dict | None = None) -> Object:
    mat = {"rigid": rigid}
    if bouncy:
        mat["bouncy"] = True
    return Object(
        id=oid,
        class_name=class_name,
        supertype="rigid_body",
        domain_state={},
        space={"position": [0.0, 0.0]},
        kinematics={"velocity": [velocity, 0.0]},
        material=mat,
        affordances=affordances or (["can_move", "can_collide"] if rigid else ["can_block"]),
        relations=relations or {},
    )


def main():
    print("=" * 60)
    print("FULL INDUCTIVE GENERALISATION DEMO")
    print("=" * 60)
    print()

    # ------------------------------------------------------------------
    # Positive instances
    # ------------------------------------------------------------------
    print("POSITIVE INSTANCES (human teaches: these are COLLISIONS)")
    print("-" * 60)

    p1_o1 = make_obj("ball_1", "ball", velocity=2.0,
                     affordances=["can_move", "can_collide"],
                     relations={"collision_course": ["wall_1"]})
    p1_o2 = make_obj("wall_1", "wall", velocity=0.0,
                     affordances=["can_block"], relations={})

    p2_o1 = make_obj("car_1", "car", velocity=5.0,
                     affordances=["can_move", "can_collide"],
                     relations={"collision_course": ["barrier_1"]})
    p2_o2 = make_obj("barrier_1", "barrier", velocity=0.0,
                     affordances=["can_block"], relations={})

    print("  Instance 1: ball (moving, rigid) + wall (stationary, rigid, blocks)")
    print("  Instance 2: car (moving, rigid) + barrier (stationary, rigid, blocks)")
    print()

    pos1 = extract_instance_descriptor(
        "pos1", {"ball_1": p1_o1, "wall_1": p1_o2}, [0, 1, 2], "COLLISION"
    )
    pos2 = extract_instance_descriptor(
        "pos2", {"car_1": p2_o1, "barrier_1": p2_o2}, [0, 1, 2], "COLLISION"
    )

    # ------------------------------------------------------------------
    # Negative instance
    # ------------------------------------------------------------------
    print("NEGATIVE INSTANCE (human teaches: this is NOT a COLLISION)")
    print("-" * 60)

    n1_o1 = make_obj("ball_1", "ball", velocity=2.0, bouncy=True,
                     affordances=["can_move", "can_collide"],
                     relations={"collision_course": ["wall_1"]})
    n1_o2 = make_obj("wall_1", "wall", velocity=0.0,
                     affordances=["can_block"], relations={})

    print("  Instance 3: bouncing ball (moving, rigid, BOUNCY) + wall")
    print("  Outcome: ball bounces off → not a collision (it doesn't stop)")
    print()

    neg1 = extract_instance_descriptor(
        "neg1", {"ball_1": n1_o1, "wall_1": n1_o2}, [0, 1, 2], "BOUNCE"
    )

    n2_o1 = make_obj(
        "ball_1", "ball", velocity=2.0, rigid=False,
        affordances=["can_move", "can_collide"],
        relations={"collision_course": ["wall_1"]},
    )
    n2_o2 = make_obj(
        "wall_1", "wall", velocity=0.0,
        affordances=["can_block"], relations={},
    )
    print("  Instance 4: soft ball (rigid=False) + wall → not a collision")
    print("  Outcome: material value differs from the positive rigid=True")
    print()

    neg2 = extract_instance_descriptor(
        "neg2", {"ball_1": n2_o1, "wall_1": n2_o2}, [0, 1, 2], "NOT_COLLISION"
    )

    # ------------------------------------------------------------------
    # Generalise
    # ------------------------------------------------------------------
    print("ANYA PERFORMS INDUCTIVE GENERALISATION")
    print("-" * 60)

    book = ObjectBook()
    concept = generalise_from_multiple(
        positives=[pos1, pos2],
        negatives=[neg1, neg2],
        label="COLLISION",
    )
    book.add(concept)
    assert book.concepts[concept.name] is concept
    assert concept.status == "provisional"

    print(f"Concept: {concept.name}")
    print(f"Object slots: {concept.object_slots}")
    print(f"Supertype: {concept.supertype}")
    print(f"Subtypes: {concept.subtypes}")
    print()
    print("Generalised rule (human-readable):")
    for line in concept.human_rule.splitlines():
        print(f"  {line}")
    print()
    assert "must_not:" in concept.human_rule
    assert "obj_1.material.bouncy != True" in concept.human_rule
    assert "obj_1.material.rigid != False" in concept.human_rule
    print(f"  ✓ Stored in ObjectBook as provisional proposal '{concept.name}'.")
    print()

    # ------------------------------------------------------------------
    # Test matching
    # ------------------------------------------------------------------
    print("TESTING THE GENERALISED CONCEPT AGAINST NEW OBJECTS")
    print("-" * 60)

    test_cases = [
        ("truck + gate (both rigid, truck moves, gate blocks)",
         {"obj_1": make_obj("truck_1", "truck", velocity=3.0,
                            affordances=["can_move", "can_collide"],
                            relations={"collision_course": ["gate_1"]}),
          "obj_2": make_obj("gate_1", "gate", velocity=0.0,
                            affordances=["can_block"], relations={})},
         True),
        ("car + barrier (same as positive instance 2)",
         {"obj_1": make_obj("car_1", "car", velocity=5.0,
                            affordances=["can_move", "can_collide"],
                            relations={"collision_course": ["barrier_1"]}),
          "obj_2": make_obj("barrier_1", "barrier", velocity=0.0,
                            affordances=["can_block"], relations={})},
         True),
        ("sandbag + debris (sandbag is NOT rigid)",
         {"obj_1": make_obj("sandbag_1", "sandbag", velocity=1.0, rigid=False,
                            affordances=["can_move", "can_collide"],
                            relations={"collision_course": ["debris_1"]}),
          "obj_2": make_obj("debris_1", "debris", velocity=0.0,
                            affordances=["can_block"], relations={})},
         False),
        ("bouncing ball + wall (negative pattern)",
         {"obj_1": make_obj("bounce_ball_1", "ball", velocity=2.0, bouncy=True,
                            affordances=["can_move", "can_collide"],
                            relations={"collision_course": ["wall_1"]}),
          "obj_2": make_obj("wall_1", "wall", velocity=0.0,
                            affordances=["can_block"], relations={})},
         False),
        ("soft ball + wall (rigid material value differs)",
         {"obj_1": make_obj("soft_ball_1", "ball", velocity=2.0, rigid=False,
                            affordances=["can_move", "can_collide"],
                            relations={"collision_course": ["wall_1"]}),
          "obj_2": make_obj("wall_1", "wall", velocity=0.0,
                            affordances=["can_block"], relations={})},
         False),
    ]

    for desc, bound, expected in test_cases:
        result = match_concept_against_objects(concept.recognizer_spec, bound)
        assert result is expected, f"{desc}: expected {expected}, got {result}"
        status = "MATCH" if result else "NO MATCH"
        print(f"  {desc}: {status}")

    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("  ANYA generalised from 2 positive instances + 2 negative instances.")
    print("  The LGG found: both objects rigid_body, obj_1 moves/collides,")
    print("  obj_2 blocks.  Negatives added: obj_1 must NOT be bouncy and")
    print("  must NOT have material.rigid == False.")
    print("  The concept correctly matches new objects (truck+gate) and")
    print("  rejects non-matches (sandbag, bouncing ball, soft ball).")
    print()
    print("=" * 60)


if __name__ == "__main__":
    main()

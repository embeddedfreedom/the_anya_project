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
Multiple objects with attributes — ANYA deduces the general pattern.

Human creates N objects (ball, wall, floor, second ball) each with
attributes (space, kinematics, material, relations) and teaches ANYA
one instance: "ball hits wall and stops → COLLISION".

ANYA deduces:
- obj_1 hits obj_2 while obj_3 supports obj_2 → COLLISION
- variable substitution for all N objects
- shared supertype promotion
- spatiotemporal relations across steps
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.book import ObjectBook
from core.generalize import evaluate_concept_chain, match_concept_against_objects
from core.object import Object
from core.teacher import teach_instance


def make_obj(oid: str, class_name: str, velocity: float = 0.0,
             rigid: bool = True, supertype: str = "rigid_body",
             affordances: list[str] | None = None,
             relations: dict | None = None) -> Object:
    return Object(
        id=oid,
        class_name=class_name,
        supertype=supertype,
        domain_state={"size": "medium"},
        space={"position": [0.0, 0.0]},
        kinematics={"velocity": [velocity, 0.0]},
        material={"rigid": rigid, "deformable": False},
        affordances=affordances or (["can_move"] if rigid else ["can_block"]),
        relations=relations or {},
    )


def main():
    book = ObjectBook()

    # ------------------------------------------------------------------
    # Human creates 4 objects with attributes.
    # ------------------------------------------------------------------
    ball = make_obj(
        "ball_1", "ball", velocity=2.0, rigid=True,
        affordances=["can_move", "can_collide"],
        relations={"collision_course": ["wall_1"]},
    )

    wall = make_obj(
        "wall_1", "wall", velocity=0.0, rigid=True,
        affordances=["can_block"],
        relations={},
    )

    floor = make_obj(
        "floor_1", "floor", velocity=0.0, rigid=True,
        affordances=["can_support"],
        relations={"supports": ["wall_1"]},
    )

    ball2 = make_obj(
        "ball_2", "ball", velocity=0.0, rigid=True,
        affordances=["can_move", "can_collide"],
        relations={},
    )

    print("=" * 60)
    print("MULTI-OBJECT DEDUCTION (N=4 objects)")
    print("=" * 60)
    print()

    objects = {
        "ball_1": ball,
        "wall_1": wall,
        "floor_1": floor,
        "ball_2": ball2,
    }

    print("Human teaches: ball hits wall and stops → COLLISION")
    print(f"  Observed over steps: [0, 1, 2]")
    print()

    for oid, obj in objects.items():
        print(f"  Object: {oid}")
        print(f"    class_name={obj.class_name}, supertype={obj.supertype}")
        print(f"    kinematics={obj.kinematics}")
        print(f"    material={obj.material}")
        print(f"    relations={obj.relations}")
        print()

    # ------------------------------------------------------------------
    # ANYA deduces.
    # ------------------------------------------------------------------
    result = teach_instance(
        objects=objects,
        label="COLLISION",
        book=book,
        steps=[0, 1, 2],
    )

    human = result["human"]
    deduced = result["deduced"]

    print("=" * 60)
    print("ANYA'S DEDUCTION")
    print("=" * 60)
    print()

    print(f"LAYER 0 — Human rule (specific instance):")
    print(f"  name={human.name}, layer_index={human.layer_index}")
    print(f"  object_slots={human.object_slots}  (bound to {human.generalized_from})")
    print(f"  rule:")
    for line in human.human_rule.splitlines():
        print(f"    {line}")
    print()

    print(f"LAYER 1 — ANYA deduced (generalised pattern):")
    print(f"  name={deduced.name}, layer_index={deduced.layer_index}")
    print(f"  parent_concept={deduced.parent_concept}")
    print(f"  object_slots={deduced.object_slots}  (obj_1 .. obj_{deduced.object_slots})")
    print(f"  supertype={deduced.supertype}")
    print(f"  subtypes={deduced.subtypes}")
    print(f"  temporal_horizon={deduced.temporal_horizon} steps")
    print(f"  rule:")
    for line in deduced.human_rule.splitlines():
        print(f"    {line}")
    print()

    # ------------------------------------------------------------------
    # Show it applies to a completely different set of objects.
    # ------------------------------------------------------------------
    print("=" * 60)
    print("THE DEDUCED RULE APPLIES TO ANY NEW OBJECTS")
    print("=" * 60)
    print()

    car = make_obj(
        "car_1", "car", velocity=5.0, rigid=True,
        affordances=["can_move", "can_collide"],
        relations={"collision_course": ["barrier_1"]},
    )
    barrier = make_obj(
        "barrier_1", "barrier", velocity=0.0, rigid=True,
        affordances=["can_block"],
        relations={},
    )
    ground = make_obj(
        "ground_1", "ground", velocity=0.0, rigid=True,
        affordances=["can_support"],
        relations={"supports": ["barrier_1"]},
    )
    rock = make_obj(
        "rock_1", "rock", velocity=0.0, rigid=True,
        affordances=["can_move", "can_collide"],
        relations={},
    )

    new_objects = {"car_1": car, "barrier_1": barrier, "ground_1": ground, "rock_1": rock}

    print(f"  New objects: car_1 (car), barrier_1 (barrier), ground_1 (ground), rock_1 (rock)")
    print(f"  All share supertype: rigid_body")
    print(f"  car_1 has collision_course → barrier_1 (like ball_1 → wall_1)")
    print(f"  ground_1 supports barrier_1 (like floor_1 supports wall_1)")
    print()

    bound_new = {
        "obj_1": car,
        "obj_2": barrier,
        "obj_3": ground,
        "obj_4": rock,
    }
    spec_match = match_concept_against_objects(
        deduced.recognizer_spec, bound_new, book=book
    )
    chain_match, chain_trace = evaluate_concept_chain(
        deduced, bound_new, book, max_layers=3
    )
    print("  ANYA evaluates the deduced LAYER 1 rule against these objects:")
    print(f"    compiled rule match: {spec_match}")
    print(f"    chained evaluation:  {chain_match}")
    print(f"    chain trace:         {' -> '.join(chain_trace)}")
    assert spec_match is True
    assert chain_match is True
    assert chain_trace == ["COLLISION::L1", "COLLISION"]
    print()

    print("NEGATIVE CHECK (barrier is not rigid):")
    weak_barrier = make_obj(
        "barrier_2", "barrier", velocity=0.0, rigid=False,
        affordances=["can_block"], relations={},
    )
    negative_match = match_concept_against_objects(
        deduced.recognizer_spec,
        {
            "obj_1": car,
            "obj_2": weak_barrier,
            "obj_3": ground,
            "obj_4": rock,
        },
        book=book,
    )
    print(f"  compiled rule match: {negative_match}")
    assert negative_match is False
    print()

    # ------------------------------------------------------------------
    # Both concepts were created in the Object Book; the human reviews
    # and promotes the deduced layer.
    # ------------------------------------------------------------------
    print("OBJECT BOOK AND HUMAN PROMOTION:")
    print("-" * 60)
    assert "COLLISION" in book.concepts
    assert "COLLISION::L1" in book.concepts
    book.promote(deduced.name, author="human")
    print(f"  {human.name}: layer_index={human.layer_index}, "
          f"status={human.status}")
    print(f"  {deduced.name}: layer_index={deduced.layer_index}, "
          f"status={deduced.status} (promoted by human)")
    assert deduced.status == "active"
    print()
    print("  Result: MATCH — ANYA classifies this new situation as COLLISION")
    print("  because the generalised rule covers ANY N objects with the same")
    print("  attribute pattern, not just ball/wall/floor/ball2.")
    print()

    print("=" * 60)


if __name__ == "__main__":
    main()

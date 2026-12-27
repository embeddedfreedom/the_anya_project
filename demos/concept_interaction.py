#!/usr/bin/env python3
# Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
"""
Concept interaction demo.

Two independent 2-object concepts:
  Concept A: APPROACHES  — obj_1 moves toward obj_2  (car approaches intersection)
  Concept B: BLOCKS      — obj_1 prevents obj_2      (pedestrian blocks intersection)

They share object `intersection_1`.  ANYA composes them into a third concept:
  Concept C: STOPS_AT    — obj_1 approaches obj_2 AND obj_3 blocks obj_2
                           → obj_1 stops

This shows concepts interacting through shared objects.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.book import ObjectBook, Concept
from core.object import Object
from core.generalize import generalise_instance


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

    print("=" * 60)
    print("CONCEPT INTERACTION DEMO")
    print("=" * 60)
    print()

    # ------------------------------------------------------------------
    # Concept A: APPROACHES — car approaches intersection
    # ------------------------------------------------------------------
    print("CONCEPT A: APPROACHES  (2 objects)")
    print("-" * 60)

    car = make_obj(
        "car_1", "car", velocity=5.0, rigid=True,
        affordances=["can_move", "can_collide"],
        relations={"approaches": ["intersection_1"]},
    )
    intersection = make_obj(
        "intersection_1", "intersection", velocity=0.0, rigid=True,
        affordances=["can_block"],
        relations={},
    )

    print(f"  Object 1: car_1 (class=car, velocity=5.0)")
    print(f"  Object 2: intersection_1 (class=intersection, velocity=0.0)")
    print(f"  Relation: car_1.approaches → intersection_1")
    print()

    result_a = generalise_instance(
        objects={"car_1": car, "intersection_1": intersection},
        label="APPROACHES",
        steps=[0, 1, 2],
    )
    result_a.status = "active"
    result_a.layer_index = 0
    result_a.parent_concept = None
    result_a.concept_chain = ["APPROACHES"]
    result_a.layer = "human"
    book.add(result_a)

    print(f"ANYA deduced LAYER 1: obj_1 approaches obj_2")
    print(f"  rule: {result_a.human_rule.replace(chr(10), ' | ')}")
    print()

    # ------------------------------------------------------------------
    # Concept B: BLOCKS — pedestrian blocks intersection
    # ------------------------------------------------------------------
    print("CONCEPT B: BLOCKS  (2 objects, different concept)")
    print("-" * 60)

    pedestrian = make_obj(
        "pedestrian_1", "pedestrian", velocity=1.0, rigid=True,
        affordances=["can_move", "can_block"],
        relations={"blocks": ["intersection_1"]},
    )

    print(f"  Object 1: pedestrian_1 (class=pedestrian, velocity=1.0)")
    print(f"  Object 2: intersection_1 (class=intersection, velocity=0.0)")
    print(f"  Relation: pedestrian_1.blocks → intersection_1")
    print(f"  Shared object with Concept A: intersection_1")
    print()

    result_b = generalise_instance(
        objects={"pedestrian_1": pedestrian, "intersection_1": intersection},
        label="BLOCKS",
        steps=[0, 1, 2],
    )
    result_b.status = "active"
    result_b.layer_index = 0
    result_b.parent_concept = None
    result_b.concept_chain = ["BLOCKS"]
    result_b.layer = "human"
    book.add(result_b)

    print(f"ANYA deduced LAYER 1: obj_1 blocks obj_2")
    print(f"  rule: {result_b.human_rule.replace(chr(10), ' | ')}")
    print()

    # ------------------------------------------------------------------
    # Concept C: STOPS_AT — interaction of A + B through shared object
    # ------------------------------------------------------------------
    print("CONCEPT C: STOPS_AT  (interaction of A + B)")
    print("-" * 60)
    print("  Composition: APPROACHES(car, intersection) AND BLOCKS(pedestrian, intersection)")
    print("  Shared object: intersection_1")
    print("  Result: car stops at intersection")
    print()

    composed_rule = (
        "when obj_1 approaches obj_2\n"
        "  and obj_3 blocks obj_2\n"
        "  and obj_1, obj_3 share supertype 'rigid_body'\n"
        "  and obj_2 is the same object in both relations\n"
        "then concept = STOPS_AT"
    )

    composed = Concept(
        name="STOPS_AT",
        version=1,
        status="provisional",
        source="composed",
        class_type="object",
        supertype="rigid_body",
        subtypes=["car", "pedestrian", "intersection"],
        object_slots=3,
        temporal_horizon=3,
        generalized_from=["car_1", "pedestrian_1", "intersection_1"],
        proposed_by="composition",
        layer_index=0,
        parent_concept=None,
        concept_chain=["APPROACHES", "BLOCKS", "STOPS_AT"],
        layer="composed",
        human_rule=composed_rule,
        composition={
            "operator": "AND",
            "bases": ["APPROACHES", "BLOCKS"],
            "parameters": {"shared_object": "obj_2"},
        },
        recognizer_spec=None,
        allowed_actions=[],
        min_confidence=0.5,
        distance_threshold=0.3,
    )
    book.add(composed)

    print(f"  name={composed.name}, layer={composed.layer}")
    print(f"  composition bases: {composed.composition['bases']}")
    print(f"  shared object parameter: {composed.composition['parameters']}")
    print(f"  rule:")
    for line in composed.human_rule.splitlines():
        print(f"    {line}")
    print()

    # ------------------------------------------------------------------
    # Show interaction: apply both concepts to same shared object
    # ------------------------------------------------------------------
    print("CONCEPT INTERACTION IN ACTION:")
    print("-" * 60)
    print(f"  Scenario: car_1 approaches intersection_1  AND  pedestrian_1 blocks intersection_1")
    print()
    print("  Concept A (APPROACHES) fires:  car_1 → intersection_1")
    print("  Concept B (BLOCKS) fires:      pedestrian_1 → intersection_1")
    print(f"  Shared object: intersection_1  ← both concepts reference this")
    print()
    print("  ANYA composes them → Concept C (STOPS_AT):")
    print("    car_1 STOPS_AT intersection_1  (because pedestrian_1 blocks it)")
    print()

    print("=" * 60)


if __name__ == "__main__":
    main()

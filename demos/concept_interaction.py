#!/usr/bin/env python3
# Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
"""
Concept interaction demo.

Two base concepts share an object slot:
  Concept A: APPROACHES — obj_1 approaches obj_2  (car approaches intersection)
  Concept B: BRAKING    — obj_1 has braking affordance  (the car can brake)

They share object `obj_1` (the car).  ANYA composes them into a third concept:
  Concept C: STOPS_AT   — APPROACHES(obj_1, obj_2) AND BRAKING(obj_1)
                          → car stops at intersection

This shows concepts interacting through shared objects, with concept creation
through `teach_instance()` and real composition evaluation through
`evaluate_concept_chain()`.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.book import ObjectBook, Concept
from core.object import Object
from core.generalize import evaluate_concept_chain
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

    print("  Objects: car_1 (car), intersection_1 (intersection)")
    print("  Relation: car_1.approaches → intersection_1")
    print()

    taught_a = teach_instance(
        objects={"car_1": car, "intersection_1": intersection},
        label="APPROACHES",
        book=book,
        steps=[0, 1, 2],
    )
    concept_a = taught_a["deduced"]  # APPROACHES::L1 (executable generalisation)

    print(f"  Created human layer:  {taught_a['human'].name}")
    print(f"  Created deduced layer: {concept_a.name} "
          f"(layer_index={concept_a.layer_index})")
    print(f"  rule: {concept_a.human_rule.replace(chr(10), ' | ')}")
    print()

    # ------------------------------------------------------------------
    # Concept B: BRAKING — car has braking capability
    # ------------------------------------------------------------------
    print("CONCEPT B: BRAKING  (1 object, shared car slot)")
    print("-" * 60)

    braking_car = make_obj(
        "car_1", "car", velocity=5.0, rigid=True,
        affordances=["can_move", "can_collide", "can_brake"],
        relations={},
    )

    print("  Object: car_1 (car with affordance can_brake)")
    print()

    taught_b = teach_instance(
        objects={"car_1": braking_car},
        label="BRAKING",
        book=book,
        steps=[0, 1, 2],
    )
    concept_b = taught_b["deduced"]  # BRAKING::L1

    print(f"  Created human layer:  {taught_b['human'].name}")
    print(f"  Created deduced layer: {concept_b.name} "
          f"(layer_index={concept_b.layer_index})")
    print(f"  rule: {concept_b.human_rule.replace(chr(10), ' | ')}")
    print()

    # ------------------------------------------------------------------
    # Concept C: STOPS_AT — interaction of A + B through shared obj_1
    # ------------------------------------------------------------------
    print("CONCEPT C: STOPS_AT  (interaction of A + B)")
    print("-" * 60)
    print(f"  Composition: {concept_a.name}(obj_1, obj_2) AND {concept_b.name}(obj_1)")
    print("  Shared object: obj_1 (the car)")
    print("  Result: car approaches intersection AND can brake → stops at it")
    print()

    composed = Concept(
        name="STOPS_AT",
        version=1,
        status="provisional",
        source="composed",
        class_type="object",
        supertype="rigid_body",
        subtypes=["car", "intersection"],
        object_slots=2,
        temporal_horizon=3,
        generalized_from=["car_1", "intersection_1"],
        proposed_by="composition",
        layer_index=0,
        parent_concept=None,
        concept_chain=[concept_a.name, concept_b.name, "STOPS_AT"],
        layer="composed",
        human_rule=None,
        recognizer_spec=None,
        composition={
            "operator": "AND",
            "bases": [concept_a.name, concept_b.name],
            "parameters": {"shared_object": "obj_1"},
        },
        allowed_actions=[],
        min_confidence=0.5,
        distance_threshold=0.3,
    )
    book.add(composed)

    print(f"  Created composed concept: {composed.name} "
          f"(bases={composed.composition['bases']})")
    print(f"  ObjectBook concepts: {sorted(book.concepts)}")
    print()

    # ------------------------------------------------------------------
    # Evaluate the composed concept on a new car/intersection pair.
    # ------------------------------------------------------------------
    print("CONCEPT INTERACTION IN ACTION:")
    print("-" * 60)

    new_car = make_obj(
        "car_2", "car", velocity=3.0, rigid=True,
        affordances=["can_move", "can_collide", "can_brake"],
        relations={"approaches": ["intersection_2"]},
    )
    new_intersection = make_obj(
        "intersection_2", "intersection", velocity=0.0, rigid=True,
        affordances=["can_block"],
    )

    matched, chain_trace = evaluate_concept_chain(
        composed,
        {"obj_1": new_car, "obj_2": new_intersection},
        book,
        max_layers=3,
    )
    print(f"  Braking car approaches intersection: matched={matched}")
    print(f"    chain trace: {' -> '.join(chain_trace)}")
    assert matched is True
    assert concept_a.name in chain_trace
    assert concept_b.name in chain_trace

    non_braking_car = make_obj(
        "car_3", "car", velocity=3.0, rigid=True,
        affordances=["can_move", "can_collide"],
        relations={"approaches": ["intersection_2"]},
    )
    negative_matched, _ = evaluate_concept_chain(
        composed,
        {"obj_1": non_braking_car, "obj_2": new_intersection},
        book,
        max_layers=3,
    )
    print(f"  Non-braking car approaches intersection: matched={negative_matched}")
    assert negative_matched is False
    print()

    # ------------------------------------------------------------------
    # Human review promotes the composed concept.
    # ------------------------------------------------------------------
    book.promote(composed.name, author="human")
    print(f"  Human review promoted {composed.name}: status={composed.status}")
    assert composed.status == "active"
    print()

    print("=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()

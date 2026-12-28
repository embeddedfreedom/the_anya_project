#!/usr/bin/env python3
# Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
"""
N-layer inductive deduction demo.

Shows ANYA creating multiple layers from objects with attributes:

Layer 0 (human):  ball_1 hits wall_1 -> COLLISION
Layer 1 (ANYA):   obj_1 hits obj_2 -> COLLISION  (deduced from layer 0)
Layer 2 (ANYA):   any object hits any object -> COLLISION  (deduced from layer 1)

Each layer is saved as a separate Concept in the Object Book, linked by
parent_concept and concept_chain.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.book import ObjectBook
from core.object import Object
from core.teacher import teach_instance, deduce_from


def make_obj(oid: str, class_name: str, velocity: float = 0.0,
             rigid: bool = True) -> Object:
    return Object(
        id=oid,
        class_name=class_name,
        supertype="rigid_body",
        domain_state={},
        space={"position": [0.0, 0.0]},
        kinematics={"velocity": [velocity, 0.0]},
        material={"rigid": rigid},
        affordances=["can_move"] if rigid else [],
        relations={"collision_course": []},
    )


def main():
    book = ObjectBook()

    # ------------------------------------------------------------------
    # Human creates objects with attributes and teaches layer 0.
    # ------------------------------------------------------------------
    print("=" * 60)
    print("N-LAYER INDUCTIVE DEDUCTION")
    print("=" * 60)
    print()

    ball = make_obj("ball_1", "ball", velocity=2.0, rigid=True)
    wall = make_obj("wall_1", "wall", velocity=0.0, rigid=True)

    print("Human teaches: ball_1 hits wall_1 -> COLLISION")
    print(f"  ball_1: class_name={ball.class_name}, supertype={ball.supertype}")
    print(f"  wall_1: class_name={wall.class_name}, supertype={wall.supertype}")
    print()

    result = teach_instance(
        objects={"ball_1": ball, "wall_1": wall},
        label="COLLISION",
        book=book,
        steps=[0, 1, 2],
    )

    human = result["human"]
    layer1 = result["deduced"]

    print(f"LAYER 0 (human):")
    print(f"  name={human.name}, layer_index={human.layer_index}")
    print(f"  parent_concept={human.parent_concept}")
    print(f"  concept_chain={human.concept_chain}")
    print(f"  rule: {human.human_rule.replace(chr(10), ' | ')}")
    print()

    print(f"LAYER 1 (ANYA deduced from layer 0):")
    print(f"  name={layer1.name}, layer_index={layer1.layer_index}")
    print(f"  parent_concept={layer1.parent_concept}")
    print(f"  concept_chain={layer1.concept_chain}")
    print(f"  rule: {layer1.human_rule.replace(chr(10), ' | ')}")
    print()

    # ------------------------------------------------------------------
    # ANYA deduces layer 2 from layer 1 using new objects.
    # ------------------------------------------------------------------
    car = make_obj("car_1", "car", velocity=5.0, rigid=True)
    barrier = make_obj("barrier_1", "barrier", velocity=0.0, rigid=True)

    print("ANYA deduces layer 2 from layer 1 (car hits barrier):")
    print(f"  car_1: class_name={car.class_name}, supertype={car.supertype}")
    print(f"  barrier_1: class_name={barrier.class_name}, supertype={barrier.supertype}")
    print()

    layer2 = deduce_from(
        parent_concept=layer1,
        objects={"car_1": car, "barrier_1": barrier},
        book=book,
        label="COLLISION",
        steps=[0, 1, 2],
    )

    print(f"LAYER 2 (ANYA deduced from layer 1):")
    print(f"  name={layer2.name}, layer_index={layer2.layer_index}")
    print(f"  parent_concept={layer2.parent_concept}")
    print(f"  concept_chain={layer2.concept_chain}")
    print(f"  rule: {layer2.human_rule.replace(chr(10), ' | ')}")
    print()

    # ------------------------------------------------------------------
    # Show all layers in the book.
    # ------------------------------------------------------------------
    print("ALL LAYERS IN OBJECT BOOK:")
    print("-" * 60)
    for name, concept in book.concepts.items():
        print(f"  {name}: layer_index={concept.layer_index}, "
              f"layer={concept.layer}, "
              f"parent={concept.parent_concept}, "
              f"chain={concept.concept_chain}, "
              f"status={concept.status}")
    print()

    # ------------------------------------------------------------------
    # Show that ANYA can keep deducing (N layers).
    # ------------------------------------------------------------------
    print("ANYA can continue deducing layers up to the configured cap:")
    print("  layer_index 0 -> human rule (specific objects)")
    print("  layer_index 1 -> deduced (variables + shared supertype)")
    print("  layer_index 2 -> deduced again (further generalised)")
    print("  ... capped by max_layers (default 3)")
    print()
    print("=" * 60)


if __name__ == "__main__":
    main()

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
N-layer inductive deduction demo.

Shows ANYA creating multiple layers from objects with attributes:

Layer 0 (human):  ball_1 hits wall_1 -> COLLISION
Layer 1 (ANYA):   obj_1 hits obj_2 -> COLLISION  (deduced from layer 0)
Layer 2 (ANYA):   any object hits any object -> COLLISION  (deduced from layer 1)
Layer 3 (ANYA):   further generalised layer while within max_layers

Each layer is saved as a separate Concept in the Object Book, linked by
parent_concept and concept_chain.  The demo also verifies executable chain
evaluation and the max_layers cap.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.book import ObjectBook
from core.generalize import evaluate_concept_chain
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
    # A third deduced layer still fits under the default max_layers=3.
    # ------------------------------------------------------------------
    truck = make_obj("truck_1", "truck", velocity=4.0, rigid=True)
    gate = make_obj("gate_1", "gate", velocity=0.0, rigid=True)

    layer3 = deduce_from(
        parent_concept=layer2,
        objects={"truck_1": truck, "gate_1": gate},
        book=book,
        label="COLLISION",
        steps=[0, 1, 2],
    )

    print(f"LAYER 3 (ANYA deduced from layer 2):")
    print(f"  name={layer3.name}, layer_index={layer3.layer_index}")
    print(f"  parent_concept={layer3.parent_concept}")
    print(f"  concept_chain={layer3.concept_chain}")
    print()

    # ------------------------------------------------------------------
    # Evaluate the deepest layer against new objects and prove the
    # chain of parents is walked.
    # ------------------------------------------------------------------
    print("EVALUATE LAYER 3 AGAINST NEW OBJECTS (bike hits fence):")
    bike = make_obj("bike_1", "bike", velocity=3.0, rigid=True)
    fence = make_obj("fence_1", "fence", velocity=0.0, rigid=True)
    matched, chain_trace = evaluate_concept_chain(
        layer3,
        {"obj_1": bike, "obj_2": fence},
        book,
        max_layers=3,
    )
    print(f"  matched={matched}")
    print(f"  chain_trace={' -> '.join(chain_trace)}")
    assert matched is True
    assert chain_trace == [
        "COLLISION::L3",
        "COLLISION::L2",
        "COLLISION::L1",
        "COLLISION",
    ]

    soft = make_obj("soft_1", "soft", velocity=0.0, rigid=False)
    rejected, _ = evaluate_concept_chain(
        layer3,
        {"obj_1": bike, "obj_2": soft},
        book,
        max_layers=3,
    )
    print(f"  non-rigid object matched={rejected}")
    assert rejected is False
    print()

    # ------------------------------------------------------------------
    # Attempting one more layer exceeds max_layers and is rejected.
    # ------------------------------------------------------------------
    print("ATTEMPT LAYER 4 BEYOND max_layers=3:")
    try:
        deduce_from(
            parent_concept=layer3,
            objects={
                "boat_1": make_obj("boat_1", "boat", velocity=1.0, rigid=True),
                "dock_1": make_obj("dock_1", "dock", velocity=0.0, rigid=True),
            },
            book=book,
            label="COLLISION",
            steps=[0, 1, 2],
            max_layers=3,
        )
    except ValueError as exc:
        print(f"  rejected as expected: {exc}")
    else:
        raise AssertionError("deduce_from should reject a layer beyond max_layers")
    assert "COLLISION::L4" not in book.concepts
    print()

    # ------------------------------------------------------------------
    # Show all created layers in the book.
    # ------------------------------------------------------------------
    print("ALL LAYERS IN OBJECT BOOK:")
    print("-" * 60)
    for concept in sorted(book.concepts.values(), key=lambda c: c.layer_index):
        print(f"  {concept.name}: layer_index={concept.layer_index}, "
              f"layer={concept.layer}, "
              f"parent={concept.parent_concept}, "
              f"chain={concept.concept_chain}, "
              f"status={concept.status}")
    assert len(book.concepts) == 4
    assert [c.layer_index for c in book.concepts.values()] == [0, 1, 2, 3]
    print()
    print("=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()

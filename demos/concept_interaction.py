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
Intersection concept-interaction demo.

Two base concepts share the intersection object:
  Concept A: APPROACHES — car approaches intersection
  Concept B: BLOCKS     — pedestrian blocks intersection

Both base concepts are created through `teach_instance()`, producing a
human layer (layer 0) and an executable deduced layer (layer 1).  ANYA
composes those deduced layers into a third concept:
  Concept C: STOPS_AT — APPROACHES(obj_1, obj_2) AND BLOCKS(obj_3, obj_2)
                        with BLOCKS roles mapped into the shared object map
                        → car stops at the intersection

The composed concept is evaluated through `evaluate_concept_chain()`
against a positive case (pedestrian blocking) and a negative case
(pedestrian not blocking).
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.book import Concept, ObjectBook
from core.generalize import evaluate_concept_chain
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


# ---------------------------------------------------------------------------
# ASCII tree renderer for concept layer chains
# ---------------------------------------------------------------------------

def _render_concept_tree(book: ObjectBook, root_name: str, indent: str = "",
                         _is_last: bool = True) -> None:
    """Print an ASCII tree of the concept layer chain rooted at *root_name*."""
    concept = book.concepts.get(root_name)
    if concept is None:
        return
    layer_tag = concept.layer  # "human" | "deduced" | "composed"
    status_tag = concept.status  # active | provisional
    connector = "└── " if _is_last else "├── "
    print(f"{indent}{connector}{concept.name}  [{layer_tag}]  status={status_tag}")

    # Show composition bases
    if concept.composition:
        bases = concept.composition.get("bases", [])
        child_indent = indent + ("    " if _is_last else "│   ")
        print(f"{child_indent}├─ composition AND")
        for i, base in enumerate(bases):
            child = book.concepts.get(base)
            if child is None:
                base_conn = "└── " if i == len(bases) - 1 else "├── "
                print(f"{child_indent}│   {base_conn}{base}  [missing]")
                continue
            is_last_child = i == len(bases) - 1
            _render_concept_tree(book, base, child_indent + "│   ", is_last_child)
        return

    # Show parent chain for deduced layers
    if concept.parent_concept:
        parent = book.concepts.get(concept.parent_concept)
        if parent:
            child_indent = indent + ("    " if _is_last else "│   ")
            print(f"{child_indent}└─ parent: {parent.name}  [{parent.layer}]")
            if parent.parent_concept:
                _render_concept_tree(book, parent.name, child_indent + "  ", True)


def main():
    book = ObjectBook()

    print("=" * 60)
    print("INTERSECTION CONCEPT INTERACTION DEMO")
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

    print(f"  Created human layer:   {taught_a['human'].name} "
          f"(layer_index={taught_a['human'].layer_index})")
    print(f"  Created deduced layer: {concept_a.name} "
          f"(layer_index={concept_a.layer_index}, "
          f"parent={concept_a.parent_concept})")
    print(f"  rule: {concept_a.human_rule.replace(chr(10), ' | ')}")
    print()

    # ------------------------------------------------------------------
    # Concept B: BLOCKS — pedestrian blocks intersection
    # ------------------------------------------------------------------
    print("CONCEPT B: BLOCKS  (2 objects, shares the intersection object)")
    print("-" * 60)

    pedestrian = make_obj(
        "pedestrian_1", "pedestrian", velocity=1.0, rigid=True,
        affordances=["can_move", "can_block"],
        relations={"blocks": ["intersection_1"]},
    )

    print("  Objects: pedestrian_1 (pedestrian), intersection_1 (intersection)")
    print("  Relation: pedestrian_1.blocks → intersection_1")
    print()

    taught_b = teach_instance(
        objects={"pedestrian_1": pedestrian, "intersection_1": intersection},
        label="BLOCKS",
        book=book,
        steps=[0, 1, 2],
    )
    concept_b = taught_b["deduced"]  # BLOCKS::L1

    print(f"  Created human layer:   {taught_b['human'].name} "
          f"(layer_index={taught_b['human'].layer_index})")
    print(f"  Created deduced layer: {concept_b.name} "
          f"(layer_index={concept_b.layer_index}, "
          f"parent={concept_b.parent_concept})")
    print(f"  rule: {concept_b.human_rule.replace(chr(10), ' | ')}")
    print()

    # ------------------------------------------------------------------
    # Concept C: STOPS_AT — interaction of A + B through shared obj_2
    # ------------------------------------------------------------------
    print("CONCEPT C: STOPS_AT  (interaction of A + B)")
    print("-" * 60)
    print(f"  Composition: {concept_a.name}(obj_1, obj_2) AND "
          f"{concept_b.name}(obj_3, obj_2)")
    print("  Shared object: obj_2 (the intersection)")
    print("  Result: car approaches intersection AND pedestrian blocks it "
          "→ STOPS_AT")
    print()

    role_map = {
        concept_a.name: {"obj_1": "obj_1", "obj_2": "obj_2"},
        concept_b.name: {"obj_1": "obj_3", "obj_2": "obj_2"},
    }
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
        generalized_from=["car_1", "pedestrian_1", "intersection_1"],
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
            "parameters": {
                "shared_object": "obj_2",
                "role_map": role_map,
            },
        },
        allowed_actions=[],
        min_confidence=0.5,
        distance_threshold=0.3,
    )
    book.add(composed)

    print(f"  Created composed concept: {composed.name} "
          f"(bases={composed.composition['bases']})")
    print(f"  Role map: {role_map}")
    print(f"  ObjectBook concepts: {sorted(book.concepts)}")
    assert concept_a.name in book.concepts
    assert concept_b.name in book.concepts
    assert composed.name in book.concepts
    print()

    # ------------------------------------------------------------------
    # Evaluate the composed concept on a new car/intersection/pedestrian
    # scenario: positive and negative.
    # ------------------------------------------------------------------
    print("CONCEPT INTERACTION IN ACTION:")
    print("-" * 60)

    new_car = make_obj(
        "car_2", "car", velocity=3.0, rigid=True,
        affordances=["can_move", "can_collide"],
        relations={"approaches": ["intersection_2"]},
    )
    new_intersection = make_obj(
        "intersection_2", "intersection", velocity=0.0, rigid=True,
        affordances=["can_block"],
    )
    blocking_pedestrian = make_obj(
        "pedestrian_2", "pedestrian", velocity=1.0, rigid=True,
        affordances=["can_move", "can_block"],
        relations={"blocks": ["intersection_2"]},
    )

    bound_match = {
        "obj_1": new_car,
        "obj_2": new_intersection,
        "obj_3": blocking_pedestrian,
    }
    matched, chain_trace = evaluate_concept_chain(
        composed, bound_match, book, max_layers=3,
    )
    print("  Car approaches intersection + pedestrian blocks it:")
    print(f"    matched={matched}")
    print(f"    chain trace: {' -> '.join(chain_trace)}")
    assert matched is True
    assert concept_a.name in chain_trace
    assert concept_b.name in chain_trace

    non_blocking_pedestrian = make_obj(
        "pedestrian_3", "pedestrian", velocity=1.0, rigid=True,
        affordances=["can_move", "can_block"],
        relations={},
    )
    negative_matched, negative_trace = evaluate_concept_chain(
        composed,
        {
            "obj_1": new_car,
            "obj_2": new_intersection,
            "obj_3": non_blocking_pedestrian,
        },
        book,
        max_layers=3,
    )
    print("  Car approaches intersection + pedestrian does not block it:")
    print(f"    matched={negative_matched}")
    print(f"    chain trace: {' -> '.join(negative_trace)}")
    assert negative_matched is False
    assert concept_b.name in negative_trace
    print()

    # ------------------------------------------------------------------
    # Human review promotes the composed concept.
    # ------------------------------------------------------------------
    book.promote(composed.name, author="human")
    print(f"  Human review promoted {composed.name}: status={composed.status}")
    assert composed.status == "active"
    print()

    # ------------------------------------------------------------------
    # Visualise the concept layer tree.
    # ------------------------------------------------------------------
    print("CONCEPT LAYER TREE")
    print("-" * 60)
    print()
    _render_concept_tree(book, "STOPS_AT")
    print()

    print("=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()

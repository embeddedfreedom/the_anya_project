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
"""Runtime inductive generalisation during agent interaction.

Demonstrates the real engine path: Thought Engine projection triggers
inductive generalisation when two agents interact, stores a provisional
layer-1 concept in the Object Book, and records it in DecisionTrace.

Also shows layer capping and unruled-concept logging.

Run:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/runtime_induction_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.book import ObjectBook
from core.engine import EngineConfig, ThoughtEngine
from core.generalize import (
    evaluate_concept_chain,
    induce_from_interaction,
)
from core.memory import MemorySystem
from core.object import Object
from domains.av import PROFILE, make_world


def make_obj(oid: str, class_name: str, supertype: str = "rigid_body",
             relations: dict | None = None,
             affordances: list[str] | None = None) -> Object:
    return Object(
        id=oid,
        class_name=class_name,
        supertype=supertype,
        domain_state={},
        space={"position": [0.0, 0.0]},
        kinematics={"velocity": [1.0, 0.0]},
        material={"rigid": True},
        affordances=affordances or ["can_move"],
        relations=relations or {},
        trajectory=[],
    )


def main() -> None:
    print("=" * 60)
    print("RUNTIME INDUCTIVE GENERALISATION DURING AGENT INTERACTION")
    print("=" * 60)
    print()

    # Step 1: real ThoughtEngine run with induction enabled.
    book = ObjectBook()
    memory = MemorySystem()
    config = EngineConfig(
        horizon=2,
        max_projections=200,
        enable_inductive_generalisation=True,
        max_induction_layers=3,
        induction_budget_ms=50.0,
    )
    engine = ThoughtEngine(PROFILE, memory, config, book=book)
    world = make_world()
    trace = engine.decide(world, PROFILE, trace_id="demo_runtime")

    print("STEP 1: Runtime induction during Thought Engine projection")
    print("-" * 60)
    print(f"  Selected action: {trace['selected']}")
    print(f"  Induction summary: {trace['induction']['inductions_done']} concept(s), "
          f"elapsed={trace['induction']['elapsed_ms']}ms")
    for record in trace["induction"]["records"]:
        print(f"  Induced: {record['name']}")
        print(f"    layer_index={record['layer_index']}, layer={record['layer']}, "
              f"status={record['status']}, has_rule={record['has_rule']}")
        print(f"    chain={record['concept_chain']}")
        print(f"    objects={record['objects']}")
    print(f"  Book concepts: {sorted(book.concepts)}")
    assert trace["induction"]["records"], "expected at least one induced concept"
    for record in trace["induction"]["records"]:
        assert record["name"] in book.concepts
        assert book.concepts[record["name"]].status == "provisional"
    print()

    # Step 2: evaluate the induced concept through the chain evaluator.
    print("STEP 2: Chained evaluation of the induced concept")
    print("-" * 60)
    if trace["induction"]["records"]:
        concept = book.concepts[trace["induction"]["records"][0]["name"]]
        ego = world.objects.get("ego")
        lead = world.objects.get("lead")
        if ego is not None and lead is not None:
            matched, chain_trace = evaluate_concept_chain(
                concept, {"obj_1": ego, "obj_2": lead}, book, max_layers=3
            )
            print(f"  Matches original ego/lead: {matched}")
            print(f"  Chain trace: {' -> '.join(chain_trace)}")
            assert matched is True
            assert chain_trace == [concept.name]
    print()

    # Step 3: layer cap blocks deeper runtime induction.
    print("STEP 3: Layer cap enforcement")
    print("-" * 60)
    cap_book = ObjectBook()
    car = make_obj("car_1", "car", relations={"approaches": ["gate_1"]})
    gate = make_obj("gate_1", "gate", affordances=["can_block"])
    layer1 = induce_from_interaction(
        {"car_1": car, "gate_1": gate},
        label="CAR_GATE",
        book=cap_book,
        max_layers=1,
    )
    layer2 = induce_from_interaction(
        {"car_1": car, "gate_1": gate},
        label="CAR_GATE",
        book=cap_book,
        max_layers=1,
        parent_concept=layer1["concept"],
    )
    print(f"  Layer 1 induced: {layer1['induced']} "
          f"(layer_index={layer1['concept'].layer_index})")
    print(f"  Layer 2 with max_layers=1: induced={layer2['induced']}, "
          f"reason={layer2['reason']}")
    assert layer1["induced"] is True
    assert layer2["induced"] is False
    assert layer2["reason"] == "layer_cap"
    assert layer2["concept"] is None
    print()

    # Step 4: create an unruled concept via runtime induction; it is logged
    # but not acted upon.
    print("STEP 4: Unruled concept created, logged, not acted upon")
    print("-" * 60)
    unruled_result = induce_from_interaction(
        {},
        label="MYSTERY_INTERACTION",
        book=book,
        memory=memory,
        domain="demo",
        decision_trace_id="demo_runtime",
    )
    unruled = unruled_result["concept"]
    assert unruled_result["induced"] is True
    assert unruled_result["has_rule"] is False
    assert unruled_result["logged_unruled"] is True
    assert unruled_result["discrepancy_id"] is not None
    assert unruled.status == "provisional"
    print(f"  Created concept: {unruled.name} "
          f"(status={unruled.status}, has_rule={unruled_result['has_rule']})")
    print(f"  Logged discrepancy: {unruled_result['discrepancy_id']}")
    unruled_matched, unruled_trace = evaluate_concept_chain(unruled, {}, book)
    print(f"  evaluate root unruled concept: matched={unruled_matched}, "
          f"trace={' -> '.join(unruled_trace)}")
    assert unruled_matched is False
    print()

    # Step 5: the engine never promotes induced concepts; a human does.
    print("STEP 5: Human review promotes the runtime-induced concept")
    print("-" * 60)
    induced_record = trace["induction"]["records"][0]
    induced_name = induced_record["name"]
    print(f"  Before review: {induced_name} "
          f"status={book.concepts[induced_name].status}")
    book.promote(induced_name, author="human")
    print(f"  After review:  {induced_name} "
          f"status={book.concepts[induced_name].status} (promoted by human)")
    assert book.concepts[induced_name].status == "active"
    assert induced_name in {c.name for c in book.active_concepts()}
    print()

    unruled_discrepancies = [
        d for d in memory.discrepancies.entries if d.kind == "unruled_concept"
    ]
    assert len(unruled_discrepancies) == 1
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Runtime induction records: {len(trace['induction']['records'])}")
    print(f"  Unruled discrepancies logged: {len(unruled_discrepancies)}")
    print(f"  Layer cap enforced: {layer2['induced'] is False}")
    print(f"  Human promotion applied: "
          f"{book.concepts[induced_name].status == 'active'}")
    print("=" * 60)


if __name__ == "__main__":
    main()

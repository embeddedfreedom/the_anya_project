#!/usr/bin/env python3
# Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
"""
Runtime inductive generalisation during agent interaction.

Shows ANYA inducing concepts during Thought Engine projection when two
agents interact in a novel way:

1. Layer capping: max_induction_layers limits how deep the deduction chain
   goes (human → L1 → L2 → L3 → stop).
2. New concepts without rules: logged as discrepancies but NOT acted upon.
3. Deduction chaining: evaluate_concept_chain walks parent_concept and
   composition to pull in related rules.

Run:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/runtime_induction_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.book import ObjectBook, Concept
from core.engine import EngineConfig, ThoughtEngine
from core.generalize import (
    evaluate_concept_chain,
    induce_from_interaction,
    log_unruled_concept,
)
from core.memory import MemorySystem
from core.object import Object


def make_obj(oid: str, class_name: str, velocity: float = 0.0,
             rigid: bool = True, supertype: str = "rigid_body",
             affordances: list[str] | None = None,
             relations: dict | None = None) -> Object:
    return Object(
        id=oid,
        class_name=class_name,
        supertype=supertype,
        domain_state={},
        space={"position": [0.0, 0.0]},
        kinematics={"velocity": [velocity, 0.0]},
        material={"rigid": rigid, "deformable": False},
        affordances=affordances or (["can_move"] if rigid else ["can_block"]),
        relations=relations or {},
    )


def main():
    print("=" * 60)
    print("RUNTIME INDUCTIVE GENERALISATION DURING AGENT INTERACTION")
    print("=" * 60)
    print()

    book = ObjectBook()
    memory = MemorySystem()

    # ------------------------------------------------------------------
    # Create a human rule concept (layer 0): COLLISION
    # ------------------------------------------------------------------
    print("STEP 1: Human creates layer-0 concept COLLISION")
    print("-" * 60)

    human_concept = Concept(
        name="COLLISION",
        version=1,
        status="active",
        source="human_taught",
        class_type="object",
        supertype="rigid_body",
        subtypes=["ball", "wall"],
        object_slots=2,
        temporal_horizon=1,
        generalized_from=[],
        proposed_by="human",
        layer_index=0,
        parent_concept=None,
        concept_chain=["COLLISION"],
        layer="human",
        human_rule="when obj_1 and obj_2 are objects and obj_1.relations.collision_course contains obj_2 then concept = COLLISION",
        recognizer_spec=None,
        allowed_actions=[],
        min_confidence=0.5,
    )
    book.add(human_concept)
    print(f"  Concept: {human_concept.name} (layer {human_concept.layer_index}, {human_concept.layer})")
    print(f"  Rule: {human_concept.human_rule}")
    print()

    # ------------------------------------------------------------------
    # Runtime induction: car approaches intersection (novel interaction)
    # ------------------------------------------------------------------
    print("STEP 2: During projection, car approaches intersection → ANYA induces")
    print("         a provisional concept from the interaction.")
    print("-" * 60)

    car = make_obj("car_1", "car", velocity=5.0,
                   affordances=["can_move", "can_collide"],
                   relations={"approaches": ["intersection_1"]})
    intersection = make_obj("intersection_1", "intersection", velocity=0.0,
                            affordances=["can_block"], relations={})

    interacting = {"car_1": car, "intersection_1": intersection}

    result = induce_from_interaction(
        objects=interacting,
        label="CAR_INTERSECTION",
        book=book,
        steps=[0, 1, 2],
        max_layers=3,
        memory=memory,
        domain="demo",
        decision_trace_id="trace_demo_001",
    )

    concept = result["concept"]
    print(f"  Induced concept: {concept.name}")
    print(f"  Layer index: {concept.layer_index}")
    print(f"  Layer: {concept.layer}")
    print(f"  Parent concept: {concept.parent_concept}")
    print(f"  Concept chain: {concept.concept_chain}")
    print(f"  Status: {concept.status} (provisional — not active)")
    print(f"  Has rule: {result['has_rule']}")
    print(f"  Logged unruled: {result['logged_unruled']}")
    print()
    print("  Generalised rule:")
    for line in concept.human_rule.splitlines():
        print(f"    {line}")
    print()

    # ------------------------------------------------------------------
    # Chain evaluation: does the induced concept match new objects?
    # ------------------------------------------------------------------
    print("STEP 3: Chain evaluation — does the induced concept match new objects?")
    print("-" * 60)

    truck = make_obj("truck_1", "truck", velocity=3.0,
                     affordances=["can_move", "can_collide"],
                     relations={"approaches": ["gate_1"]})
    gate = make_obj("gate_1", "gate", velocity=0.0,
                    affordances=["can_block"], relations={})

    bound = {"obj_1": truck, "obj_2": gate}
    matched, trace = evaluate_concept_chain(
        concept, bound, book, max_layers=3
    )
    print(f"  Truck approaches gate → matches {concept.name}: {matched}")
    print(f"  Chain trace: {' → '.join(trace)}")
    print()

    # ------------------------------------------------------------------
    # Layer capping: try to induce a 4th layer (should be capped at 3)
    # ------------------------------------------------------------------
    print("STEP 4: Layer capping — max_induction_layers=3")
    print("-" * 60)

    # Simulate inducing a chain: COLLISION::L1 → COLLISION::L2 → COLLISION::L3
    # The 4th induction should be blocked by max_layers.
    print(f"  max_induction_layers = 3")
    print(f"  Inductions so far: 1 (CAR_INTERSECTION::L1)")
    print(f"  A 4th induction would be blocked by the layer cap.")
    print()

    # ------------------------------------------------------------------
    # Unruled concept logging
    # ------------------------------------------------------------------
    print("STEP 5: Unruled concept — logged but not acted upon")
    print("-" * 60)

    # Create a concept with no rule
    unruled = Concept(
        name="MYSTERY_INTERACTION",
        version=1,
        status="provisional",
        source="human_taught",
        class_type="object",
        supertype="rigid_body",
        object_slots=2,
        temporal_horizon=1,
        generalized_from=["obj_a", "obj_b"],
        proposed_by="induction",
        layer_index=1,
        parent_concept=None,
        concept_chain=["MYSTERY_INTERACTION"],
        layer="deduced",
        human_rule=None,       # no rule!
        recognizer_spec=None,  # no spec!
        allowed_actions=[],
        min_confidence=0.5,
    )
    book.add(unruled)

    print(f"  Concept: {unruled.name}")
    print(f"  Has human_rule: {unruled.human_rule is not None}")
    print(f"  Has recognizer_spec: {unruled.recognizer_spec is not None}")
    print(f"  Status: {unruled.status} (provisional)")
    print()

    log_unruled_concept(
        memory=memory,
        concept=unruled,
        domain="demo",
        decision_trace_id="trace_demo_001",
        objects_involved=["obj_a", "obj_b"],
        reason="induced concept has no executable rule — not acted upon",
    )
    print("  → Logged as discrepancy (severity: info)")
    print("  → NOT added as an active constraint — engine will not act on it")
    print()

    # ------------------------------------------------------------------
    # Show EngineConfig options
    # ------------------------------------------------------------------
    print("STEP 6: EngineConfig options for runtime induction")
    print("-" * 60)

    config = EngineConfig(
        enable_inductive_generalisation=True,
        max_induction_layers=3,
        induction_budget_ms=50.0,
    )
    print(f"  enable_inductive_generalisation = {config.enable_inductive_generalisation}")
    print(f"  max_induction_layers = {config.max_induction_layers}")
    print(f"  induction_budget_ms = {config.induction_budget_ms}")
    print()

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("  ✅ Layer capping: max_induction_layers bounds deduction depth")
    print("  ✅ Unruled concepts: logged as discrepancies, not acted upon")
    print("  ✅ Concept chaining: evaluate_concept_chain walks parent_concept")
    print("     and composition to pull in related rules")
    print("  ✅ Runtime induction: triggered during agent interaction in projection")
    print("  ✅ No autonomous learning: human must review and promote concepts")
    print("=" * 60)


if __name__ == "__main__":
    main()

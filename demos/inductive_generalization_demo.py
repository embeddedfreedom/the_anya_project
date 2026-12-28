#!/usr/bin/env python3
# Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
#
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
"""Inductive generalisation demo (multi-object, spatiotemporal).

Demonstrates the human-in-the-loop induction flow:

1. Human creates objects (ball, wall) with attributes (space, kinematics,
   material) and observed over time steps.
2. Human teaches ANYA: "ball hits wall and stops → call this sanction".
3. ANYA runs inductive generalisation and proposes:
   "obj_1 hits obj_2 and stops → sanction" (object_slots=2,
   temporal_horizon=3, status=provisional).
4. Human reviews and corrects: "not all object hits are sanctions — that's
   collision."
5. ANYA retires the over-broad "sanction" proposal and the human can teach
   a narrower "collision" concept instead.

Run:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/inductive_generalization_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.book import ObjectBook
from core.generalize import evaluate_concept_chain, refine_concept
from core.memory import MemorySystem
from core.object import Object
from core.teacher import teach_instance


def make_ball() -> Object:
    return Object(
        id="ball_1",
        class_name="ball",
        supertype="rigid_body",
        domain_state={"size": "small", "color": "red"},
        space={"position": [0.0, 0.0]},
        kinematics={"velocity": [2.0, 0.0], "acceleration": [0.0, 0.0]},
        material={"rigid": True, "deformable": False},
        affordances=["can_move", "can_collide"],
        relations={"collision_course": ["wall_1"]},
        trajectory=[
            {"t": 0.0, "space": {"position": [0.0, 0.0]}, "kinematics": {"velocity": [2.0, 0.0]}},
            {"t": 0.1, "space": {"position": [0.2, 0.0]}, "kinematics": {"velocity": [2.0, 0.0]}},
            {"t": 0.2, "space": {"position": [0.4, 0.0]}, "kinematics": {"velocity": [0.0, 0.0]}},
        ],
    )


def make_wall() -> Object:
    return Object(
        id="wall_1",
        class_name="wall",
        supertype="rigid_body",
        domain_state={"size": "large", "color": "gray"},
        space={"position": [0.5, 0.0]},
        kinematics={"velocity": [0.0, 0.0], "acceleration": [0.0, 0.0]},
        material={"rigid": True, "deformable": False},
        affordances=["can_block"],
        relations={},
        trajectory=[
            {"t": 0.0, "space": {"position": [0.5, 0.0]}, "kinematics": {"velocity": [0.0, 0.0]}},
            {"t": 0.1, "space": {"position": [0.5, 0.0]}, "kinematics": {"velocity": [0.0, 0.0]}},
            {"t": 0.2, "space": {"position": [0.5, 0.0]}, "kinematics": {"velocity": [0.0, 0.0]}},
        ],
    )


def make_review_pair() -> tuple[Object, Object]:
    """Two new objects that satisfy the learned rule, including trajectories."""
    ball = Object(
        id="ball_2",
        class_name="ball",
        supertype="rigid_body",
        domain_state={"size": "small", "color": "blue"},
        space={"position": [1.0, 0.0]},
        kinematics={"velocity": [3.0, 0.0], "acceleration": [0.0, 0.0]},
        material={"rigid": True, "deformable": False},
        affordances=["can_move", "can_collide"],
        relations={"collision_course": ["wall_2"]},
        trajectory=[{"t": 0.0}, {"t": 0.1}, {"t": 0.2}],
    )
    wall = Object(
        id="wall_2",
        class_name="wall",
        supertype="rigid_body",
        domain_state={"size": "large", "color": "gray"},
        space={"position": [1.5, 0.0]},
        kinematics={"velocity": [0.0, 0.0], "acceleration": [0.0, 0.0]},
        material={"rigid": True, "deformable": False},
        affordances=["can_block"],
        relations={},
        trajectory=[{"t": 0.0}, {"t": 0.1}, {"t": 0.2}],
    )
    return ball, wall


def main() -> None:
    book = ObjectBook()
    memory = MemorySystem()

    ball = make_ball()
    wall = make_wall()

    objects = {"ball_1": ball, "wall_1": wall}
    steps = [0, 1, 2]

    print("=" * 60)
    print("INDUCTIVE GENERALISATION DEMO")
    print("=" * 60)
    print()
    print("Step 1: Human teaches ANYA an instance.")
    print("  Objects: ball_1 (ball), wall_1 (wall)")
    print("  Steps:   0, 1, 2 (spatiotemporal)")
    print("  Label:   'sanction'")
    print()

    # Human teaches: ball hits wall → "sanction". teach_instance returns both
    # the layer-0 human concept and the layer-1 deduced proposal.
    taught = teach_instance(
        objects=objects,
        label="sanction",
        book=book,
        steps=steps,
        memory=memory,
        domain="demo",
    )
    proposal = taught["deduced"]

    print(f"ANYA's proposed generalisation:")
    print(f"  Concept name:      {proposal.name}")
    print(f"  Status:            {proposal.status}")
    print(f"  Object slots:      {proposal.object_slots}")
    print(f"  Temporal horizon:  {proposal.temporal_horizon}")
    print(f"  Supertype:         {proposal.supertype}")
    print(f"  Subtypes:          {proposal.subtypes}")
    print(f"  Generalized from:  {proposal.generalized_from}")
    print(f"  Proposed by:       {proposal.proposed_by}")
    print(f"  Human rule:")
    for line in proposal.human_rule.splitlines():
        print(f"    {line}")
    print()

    # Verify the provisional deduced concept is in the book.
    stored = book.concepts.get("sanction::L1")
    assert stored is not None
    assert stored.status == "provisional"
    assert stored.object_slots == 2
    assert stored.temporal_horizon == 3
    assert stored.supertype == "rigid_body"
    print("  ✓ Provisional concept stored in ObjectBook.")
    print()

    # Verify the executable rule on new objects, including the trajectory
    # constraint learned from the positive trajectories.
    review_ball, review_wall = make_review_pair()
    matched, chain_trace = evaluate_concept_chain(
        proposal,
        {"obj_1": review_ball, "obj_2": review_wall},
        book,
        max_layers=3,
    )
    print("Executable check on a new trajectory-bearing pair:")
    print(f"  matched={matched}")
    print(f"  chain={' -> '.join(chain_trace)}")
    assert matched is True
    assert chain_trace == ["sanction::L1", "sanction"]

    review_ball.trajectory = review_ball.trajectory[:1]
    short_traj_matched, _ = evaluate_concept_chain(
        proposal,
        {"obj_1": review_ball, "obj_2": review_wall},
        book,
        max_layers=3,
    )
    print(f"  matched with too-short trajectory={short_traj_matched}")
    assert short_traj_matched is False
    print()

    print("Step 2: Human reviews and corrects ANYA's conclusion.")
    print("  Human says: 'Not all object hits are sanctions — that's collision.'")
    print()

    corrected = refine_concept(
        stored,
        correction="this is collision, not sanction",
        new_label="collision",
    )

    print(f"After correction:")
    print(f"  Concept name:  {corrected.name}")
    print(f"  Status:        {corrected.status}")
    print(f"  Version:       {corrected.version}")
    print(f"  Correction log: {corrected.version_history[-1]['summary']}")
    print()

    print("Step 3: Human can now teach a narrower 'sanction' concept")
    print("  (e.g. requiring economic context or restrictive intent).")
    print()
    print("  The deduced layer-1 proposal was corrected and retired.")
    print("  The human layer-0 concept remains active in the Object Book.")
    print()
    print("=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()

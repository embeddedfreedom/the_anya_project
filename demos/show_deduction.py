#!/usr/bin/env python3
# Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.object import Object
from core.generalize import generalise_instance


def main():
    ball = Object(
        id="ball_1",
        class_name="ball",
        supertype="rigid_body",
        domain_state={"size": "small"},
        space={"position": [0.0, 0.0]},
        kinematics={"velocity": [2.0, 0.0]},
        material={"rigid": True},
        relations={"collision_course": ["wall_1"]},
    )

    wall = Object(
        id="wall_1",
        class_name="wall",
        supertype="rigid_body",
        domain_state={"size": "large"},
        space={"position": [0.5, 0.0]},
        kinematics={"velocity": [0.0, 0.0]},
        material={"rigid": True},
        relations={},
    )

    objects = {"ball_1": ball, "wall_1": wall}

    print("=== ANYA INPUT ===")
    print(f"Object 1: {ball.class_name} | supertype={ball.supertype}")
    print(f"Object 2: {wall.class_name} | supertype={wall.supertype}")
    print()

    concept = generalise_instance(
        objects=objects,
        label="COLLISION",
        steps=[0, 1, 2],
    )

    print("=== ANYA OUTPUT (deduced concept) ===")
    print(f"Name: {concept.name}")
    print(f"Status: {concept.status}")
    print(f"Object slots: {concept.object_slots}")
    print(f"Temporal horizon: {concept.temporal_horizon} steps")
    print(f"Supertype: {concept.supertype}")
    print()
    print("Deduced rule:")
    for line in concept.human_rule.splitlines():
        print(line)


if __name__ == "__main__":
    main()

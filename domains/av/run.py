#!/usr/bin/env python3
# Copyright (C) 2026 Diptopal Basu (embeddedfreedom)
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
Start the AV domain model directly through ThoughtEngine.

Run from the repository root:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 domains/av/run.py

The AV profile is continuous-time (0.1s time_step) and expects an ego
vehicle in the scene.  Supplies a default scene with an ego vehicle,
a lead vehicle ahead, a pedestrian near the curb, and a red traffic
light — so that collision avoidance, speed limit, and traffic light
constraints all have something to evaluate.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.engine import EngineConfig, ThoughtEngine
from core.memory import MemorySystem
from domains.av import PROFILE, make_world
from trace.log import print_trace


def main() -> None:
    # Default scene: ego vehicle approaching an intersection with a red
    # light, a lead vehicle ahead, and a pedestrian near the curb.
    world = make_world(
        vehicles=[
            {"id": "ego", "role": "ego", "position": [0.0, 0.0],
             "velocity": [12.0, 0.0], "speed_limit": 30.0},
            {"id": "lead", "role": "vehicle", "position": [8.0, 0.0],
             "velocity": [10.0, 0.0], "speed_limit": 30.0},
            {"id": "ped_1", "role": "pedestrian", "position": [6.0, 3.0],
             "velocity": [0.0, 0.0]},
        ],
        pedestrians=[
            {"id": "ped_1", "position": [6.0, 3.0]},
        ],
        traffic_lights=[
            {"id": "tl_1", "position": [10.0, 0.0], "state": "red"},
        ],
        ego_id="ego",
    )
    engine = ThoughtEngine(
        PROFILE, MemorySystem(), EngineConfig(horizon=2, max_projections=200)
    )
    trace = engine.decide(world, PROFILE, trace_id="av_run")
    print_trace(trace)


if __name__ == "__main__":
    main()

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
"""Run any ANYA domain model directly through ThoughtEngine.

Usage:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py <domain>

Supported domains: chess, maze, tictactoe, go, av, scheduling

Examples:

    python3 run_domain.py chess
    python3 run_domain.py maze
    python3 run_domain.py tictactoe
    python3 run_domain.py go
    python3 run_domain.py scheduling
    python3 run_domain.py av
"""

from __future__ import annotations

import argparse
import importlib
import sys
from typing import Any

from core.engine import EngineConfig, ThoughtEngine
from core.memory import MemorySystem
from trace.log import print_trace

DOMAIN_MODULES = {
    "chess": "domains.chess",
    "maze": "domains.maze",
    "tictactoe": "domains.tictactoe",
    "go": "domains.go",
    "av": "domains.av",
    "scheduling": "domains.scheduling",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run an ANYA domain model through ThoughtEngine."
    )
    parser.add_argument(
        "domain",
        choices=sorted(DOMAIN_MODULES),
        help="Domain to run (chess, maze, tictactoe, go, av, scheduling).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=2,
        help="Engine look-ahead horizon in plies (default: 2).",
    )
    parser.add_argument(
        "--max-projections",
        type=int,
        default=200,
        help="Maximum number of Thought Copy projections (default: 200).",
    )
    parser.add_argument(
        "--trace-id",
        default="run_domain",
        help="Identifier stamped on the DecisionTrace (default: run_domain).",
    )
    args = parser.parse_args(argv)

    module_name = DOMAIN_MODULES[args.domain]
    try:
        mod = importlib.import_module(module_name)
    except ImportError as exc:
        print(f"ERROR: could not import domain module {module_name!r}: {exc}")
        return 1

    profile = getattr(mod, "PROFILE", None)
    make_world = getattr(mod, "make_world", None)
    if profile is None or make_world is None:
        print(
            f"ERROR: domain {args.domain!r} does not export PROFILE and make_world."
        )
        return 1

    # Build the initial world. AV accepts an optional vehicles list; everything
    # else takes no arguments.
    if args.domain == "av":
        world = make_world(vehicles=[{"id": "ego", "role": "ego"}])
    else:
        world = make_world()

    engine = ThoughtEngine(
        profile,
        MemorySystem(),
        EngineConfig(horizon=args.horizon, max_projections=args.max_projections),
    )
    trace = engine.decide(world, profile, trace_id=args.trace_id)
    print_trace(trace)

    selected = trace.get("selected")
    if selected:
        print(f"\nSelected action: {selected}")
    else:
        print("\nNo feasible action selected (fail-safe invoked).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

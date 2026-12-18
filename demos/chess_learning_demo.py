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
Chess Learning Demo — ANYA learns from its own games.

Demonstrates:
  1. Immediate 'flinch' learning: a move that leads to checkmate gets a
     hazard penalty, so ANYA avoids it next time in the same position.
  2. Efficiency learning: a move that reaches the goal efficiently gets
     a benefit (cost reduction), so ANYA prefers it next time.
  3. Old lessons persist: hazards decay but are never deleted unless
     repeatedly contradicted by successes.

Run:
    python3 demos/chess_learning_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.engine import EngineConfig, ThoughtEngine
from core.hazard_registry import HazardRegistry
from core.memory import MemorySystem
from core.signature import state_hash
from domains.chess import PROFILE, make_world
from trace.log import print_trace


def print_section(title: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def main() -> None:
    print_section("ANYA Chess Learning Demo")
    print(
        "ANYA learns from its own games — immediate, local, symbolic "
        "learning. No gradients, no neural networks."
    )

    registry = HazardRegistry()
    memory = MemorySystem()

    # ------------------------------------------------------------------
    # Game 1: ANYA plays e2-e4 and gets checkmated (simulated loss)
    # ------------------------------------------------------------------
    print_section("Game 1 — ANYA plays e2-e4, gets checkmated")

    world = make_world()
    engine = ThoughtEngine(
        PROFILE,
        memory,
        EngineConfig(horizon=2, max_projections=200),
        hazard_registry=registry,
    )

    trace = engine.decide(world, PROFILE, trace_id="game1_move1")
    print_trace(trace)

    selected = trace.get("selected")
    print(f"\nANYA selected: {selected}")

    # Simulate: ANYA loses the game (fail_safe fired / checkmate)
    # Record a hazard so ANYA learns not to play this move in this position
    before_hash = state_hash(world, PROFILE)
    registry.record_hazard("chess", before_hash, selected, severity=1.0)
    print(
        f"\nLearned: hazard recorded for '{selected}' — "
        f"penalty={registry.get_penalty('chess', before_hash, selected):.4f}"
    )

    # ------------------------------------------------------------------
    # Game 2: Same position, ANYA should avoid e2-e4 now
    # ------------------------------------------------------------------
    print_section("Game 2 — Same position, ANYA avoids e2-e4")

    world2 = make_world()
    engine2 = ThoughtEngine(
        PROFILE,
        memory,
        EngineConfig(horizon=2, max_projections=200),
        hazard_registry=registry,
    )

    trace2 = engine2.decide(world2, PROFILE, trace_id="game2_move1")
    print_trace(trace2)

    selected2 = trace2.get("selected")
    print(f"\nANYA selected: {selected2}")

    penalty = registry.get_penalty("chess", before_hash, "move(e2-e4)")
    if selected2 != "move(e2-e4)" and penalty > 0:
        print(
            f"\n✓ LEARNED: ANYA avoided e2-e4 (penalty={penalty:.4f}) "
            f"and chose {selected2} instead."
        )
    else:
        print(
            f"\nNote: ANYA still considered e2-e4 "
            f"(penalty={penalty:.4f}) but selected {selected2}."
        )

    # ------------------------------------------------------------------
    # Game 3: ANYA finds an efficient winning move, gets benefit
    # ------------------------------------------------------------------
    print_section("Game 3 — ANYA finds efficient winning move")

    world3 = make_world()
    engine3 = ThoughtEngine(
        PROFILE,
        memory,
        EngineConfig(horizon=2, max_projections=200),
        hazard_registry=registry,
    )

    trace3 = engine3.decide(world3, PROFILE, trace_id="game3_move1")
    print_trace(trace3)

    selected3 = trace3.get("selected")
    print(f"\nANYA selected: {selected3}")

    # Simulate: ANYA wins efficiently (low cost)
    registry.record_success(
        "chess",
        before_hash,
        selected3,
        benefit=0.4,
    )
    benefit = registry.get_benefit("chess", before_hash, selected3)
    print(
        f"\nLearned: benefit recorded for '{selected3}' — "
        f"bonus={benefit:.4f} (ANYA will prefer this efficient move)"
    )

    # ------------------------------------------------------------------
    # Game 4: Old hazard still present (unused but retained)
    # ------------------------------------------------------------------
    print_section("Game 4 — Old lesson persists (unused but retained)")

    penalty_still = registry.get_penalty("chess", before_hash, "move(e2-e4)")
    print(f"Hazard for e2-e4 still exists: penalty={penalty_still:.4f}")
    print(
        "  (Old lessons decay but are NOT deleted — "
        "they exist as unused but retained.)"
    )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print_section("Summary")
    print("  • Flinch learning: move(e2-e4) got hazard penalty after loss")
    print("  • Efficiency learning: winning move got cost bonus")
    print("  • Old lessons persist: hazard decays but is never deleted")
    print("  • All learning is symbolic — no gradients, no neural networks")
    print(
        f"  • Hazard registry stats: {registry.stats()['total_hazards']} "
        f"records tracked"
    )


if __name__ == "__main__":
    main()

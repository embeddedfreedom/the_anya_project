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
Run the Chess domain model with a detailed decision breakdown.

Run from the repository root:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 domains/chess/run.py

Prints the starting position, board geometry, ranked candidates with
cost components, the selected move, and the two-ply Thought Copy projection
(self move + predicted opponent reply) before the standard DecisionTrace.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.copy import WorldState, copy_world
from core.engine import EngineConfig, ThoughtEngine
from core.memory import MemorySystem
from domains.chess import PROFILE, make_world
from domains.chess.actions import apply_candidate, fen_from_state
from domains.chess.constraints import _count_material, _material_balance
from trace.log import print_trace


def format_board(board: list[list[str | None]]) -> str:
    """Render an 8x8 board array as an ASCII diagram (rank 8 at top)."""
    lines = ["    a b c d e f g h"]
    for index, row in enumerate(board):
        rank = 8 - index
        cells = " ".join(cell if cell is not None else "." for cell in row)
        lines.append(f"  {rank} {cells}")
    return "\n".join(lines)


def _candidate_sort_key(candidate: dict[str, Any]) -> tuple:
    return (
        0 if candidate.get("feasible") else 1,
        round(float(candidate.get("total_violation", 0.0) or 0.0), 6),
        round(float(candidate.get("cost", 0.0) or 0.0), 6),
        str(candidate.get("action_id", "")),
    )


def _format_component(value: Any) -> str:
    number = float(value or 0.0)
    if abs(number) < 0.0005:
        number = 0.0
    return f"{number:+.3f}"


def _format_breakdown(candidate: dict[str, Any]) -> str:
    breakdown = candidate.get("cost_breakdown") or {}
    return (
        f"check={_format_component(breakdown.get('check', 0.0))} "
        f"material={_format_component(breakdown.get('material', 0.0))} "
        f"safety={_format_component(breakdown.get('safety', 0.0))} "
        f"positional={_format_component(breakdown.get('positional', 0.0))}"
    )


def print_chess_detail(world: WorldState, trace: dict[str, Any]) -> None:
    """Print a detailed, deterministic summary of the chess decision."""
    ctx = world.context or {}
    board = ctx.get("board") or []
    candidates = [c for c in trace.get("candidates", []) if isinstance(c, dict)]
    selected_id = trace.get("selected")
    selected = next(
        (c for c in candidates if c.get("action_id") == selected_id), None
    )

    print("=" * 78)
    print("CHESS DETAIL  position, candidate ranking, and Thought Copy projection")
    print("=" * 78)
    print("Starting position")
    print(f"  FEN: {ctx.get('fen', '')}")
    print(
        f"  side_to_move={ctx.get('side_to_move', '')}  "
        f"material: white={_count_material(board, 'white')} "
        f"black={_count_material(board, 'black')} "
        f"balance={_material_balance(board):+d}"
    )
    print(format_board(board))
    print()

    generation = trace.get("candidate_generation") or {}
    print("Candidate generation")
    print(
        f"  generated={generation.get('generated', len(candidates))} "
        f"pruned={generation.get('pruned', 0)} "
        f"capped={generation.get('capped', 0)} "
        f"retained={generation.get('retained', len(candidates))}"
    )
    ranked = sorted(candidates, key=_candidate_sort_key)
    print("  top 5 by (feasible, violation, cost, action_id):")
    for candidate in ranked[:5]:
        print(
            f"    {candidate.get('action_id', ''):<17} "
            f"cost={float(candidate.get('cost', 0.0) or 0.0):.3f}  "
            f"{_format_breakdown(candidate)}"
        )
    if ranked:
        best_key = _candidate_sort_key(ranked[0])
        tied = [
            c
            for c in ranked
            if _candidate_sort_key(c)[:3] == best_key[:3]
        ]
        if len(tied) > 1:
            print(
                f"  tie at best cost={best_key[2]:.3f} "
                f"({len(tied)} candidates); "
                f"action_id tie-break -> {best_key[3]}"
            )
    print()

    if selected is not None:
        params = selected.get("parameters") or {}
        print("Selected candidate")
        print(
            f"  action_id: {selected.get('action_id', '')}  "
            f"piece={params.get('piece', '')} "
            f"color={params.get('color', '')} "
            f"from={params.get('from_square', '')} "
            f"to={params.get('to_square', '')}"
        )
        print(
            f"  feasible={selected.get('feasible')}  "
            f"violation={float(selected.get('total_violation', 0.0) or 0.0):.6f}  "
            f"cost={float(selected.get('cost', 0.0) or 0.0):.6f}"
        )
        print(f"  cost components: {_format_breakdown(selected)}")
        selection_key = (
            0 if selected.get("feasible") else 1,
            round(float(selected.get("total_violation", 0.0) or 0.0), 6),
            round(float(selected.get("cost", 0.0) or 0.0), 6),
            selected.get("action_id", ""),
        )
        print(f"  selection_key: {selection_key}")
        print()

        projection = selected.get("projection") or []
        print(
            f"Thought Copy projection  steps={len(projection)}  "
            f"budget_projections={(trace.get('budget') or {}).get('projections')}"
        )
        for step in projection:
            step_no = step.get("step", "")
            predictions = step.get("agent_predictions") or {}
            for agent in sorted(predictions):
                pred = predictions[agent] or {}
                print(
                    f"  step {step_no}  {agent:<12} {pred.get('action_id', ''):<17} "
                    f"basis={pred.get('basis', ''):<14} "
                    f"confidence={float(pred.get('confidence', 0.0) or 0.0):.2f}"
                )
            print(f"          world_state_hash={step.get('world_state_hash', '')}")
        print()

        # Reconstruct the projected board from the same selected move and
        # predicted opponent reply shown in the trace.
        projected = copy_world(world)
        apply_candidate(projected, params)
        for step in projection[1:]:
            predictions = step.get("agent_predictions") or {}
            for agent in sorted(predictions):
                prediction = PROFILE.predict_agent_action(projected, agent)
                if prediction is not None:
                    apply_candidate(projected, prediction)
        pctx = projected.context or {}
        pboard = pctx.get("board") or []
        pfen = fen_from_state(
            pboard,
            side_to_move=pctx.get("side_to_move", "white"),
            castling_rights=pctx.get("castling_rights"),
            en_passant_square=pctx.get("en_passant_square"),
            halfmove_clock=pctx.get("halfmove_clock", 0),
            fullmove_number=pctx.get("fullmove_number", 1),
        )
        print(
            "Projected position after 2 plies "
            f"(side_to_move={pctx.get('side_to_move', '')}, "
            f"fullmove={pctx.get('fullmove_number')})"
        )
        print(format_board(pboard))
        print(f"  FEN: {pfen}")
        print()


def main() -> None:
    world = make_world()
    engine = ThoughtEngine(
        PROFILE, MemorySystem(), EngineConfig(horizon=2, max_projections=200)
    )
    trace = engine.decide(world, PROFILE, trace_id="chess_run")
    print_chess_detail(world, trace)
    print_trace(trace)


if __name__ == "__main__":
    main()

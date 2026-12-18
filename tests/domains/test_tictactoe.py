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
"""Tic-Tac-Toe domain tests (Section 18.4).

Verifies that a brand-new game domain plugs into ALL five ANYA blocks with
zero edits to core/: reader -> Object Book -> Thought Copy -> Thought Engine
-> Memory/Learning -> DecisionTrace.

Test strategy:
- ThoughtEngine.decide()  (Blocks 1-4: reader, copy, engine, trace structure)
- Direct calls to profile.apply_candidate / evaluate_candidate / generate_candidates
  (Blocks 2-4: domain constraint enforcement, projection effects, fail-safe)
- The legacy decide() wrapper is the scheduling sanity path (single at-risk
  object); it is not the right fit for a full board game, so domain constraint
  logic is verified via direct calls instead.
"""

import unittest

from core.copy import copy_world
from core.engine import ThoughtEngine, EngineConfig
from core.memory import MemorySystem
from core.signature import state_hash

from domains.tictactoe import PROFILE, make_world
from domains.tictactoe.actions import (
    apply_candidate,
    empty_cells,
    generate_candidates,
    has_won,
)
from domains.tictactoe.constraints import evaluate_candidate
from domains.tictactoe.config import TicTacToeProfile
from domains.tictactoe.fail_safe import game_over
from domains.tictactoe.modes import fallback_modes
from domains.tictactoe.reader import TicTacToeReader


class TicTacToeDomainTests(unittest.TestCase):
    """End-to-end verification of the Tic-Tac-Toe profile on ANYA's blocks."""

    def setUp(self) -> None:
        self.memory = MemorySystem()
        self.engine = ThoughtEngine(
            PROFILE,
            self.memory,
            EngineConfig(horizon=2, max_projections=100),
        )

    # ------------------------------------------------------------------
    # Block 1: Object Reader
    # ------------------------------------------------------------------

    def test_reader_creates_objects(self) -> None:
        """Reader emits mark and cell objects from a board array."""
        board = ["X", None, "O", None, "X", None, None, None, None]
        reader = TicTacToeReader()
        result = reader.read(board, {})
        self.assertFalse(result.degraded)
        self.assertEqual(result.errors, [])

        marks = [o for o in result.objects if o.class_name == "mark"]
        cells = [o for o in result.objects if o.class_name == "cell"]
        self.assertEqual(len(marks), 3)
        self.assertEqual(len(cells), 9)
        self.assertEqual(len(result.objects), 12)

    def test_reader_rejects_bad_board(self) -> None:
        """A malformed board degrades the frame instead of crashing."""
        reader = TicTacToeReader()
        result = reader.read([None] * 5, {})
        self.assertTrue(result.degraded)
        self.assertGreater(len(result.errors), 0)
        self.assertEqual(result.objects, [])

    # ------------------------------------------------------------------
    # Block 4: Thought Engine (structure via ThoughtEngine.decide)
    # ------------------------------------------------------------------

    def test_engine_selects_move_on_fresh_board(self) -> None:
        """ThoughtEngine generates candidates and selects one on the opening."""
        world = make_world()
        trace = self.engine.decide(world, PROFILE, trace_id="ttt_open")

        self.assertEqual(trace["domain"], "tictactoe")
        self.assertIsNotNone(trace["selected"])
        self.assertIsInstance(trace["selected"], str)
        self.assertTrue(trace["selected"].startswith("move("))
        # Original world untouched (deep-copy contract).
        self.assertEqual(
            state_hash(world, PROFILE), state_hash(make_world(), PROFILE)
        )

    def test_decision_trace_has_required_fields(self) -> None:
        """Every DecisionTrace includes all required fields (Section 8.13)."""
        world = make_world()
        trace = self.engine.decide(world, PROFILE, trace_id="ttt_trace")

        required = [
            "trace_id", "timestamp", "domain", "world_state_hash", "mode",
            "goal_summary", "working_memory", "activation_chain", "candidates",
            "selected", "selection_key", "reason", "budget", "fail_safe",
        ]
        for field in required:
            self.assertIn(field, trace, f"missing trace field: {field}")
        self.assertEqual(trace["domain"], "tictactoe")
        self.assertEqual(trace["mode"], "normal")
        self.assertIsInstance(trace["candidates"], list)
        self.assertGreaterEqual(len(trace["candidates"]), 1)
        self.assertIn("projections", trace["budget"])
        self.assertIn("elapsed_ms", trace["budget"])

    def test_deterministic(self) -> None:
        """Section 15.6: equal inputs produce equal traces and choices."""
        trace_a = self.engine.decide(make_world(), PROFILE, trace_id="det")
        trace_b = self.engine.decide(make_world(), PROFILE, trace_id="det")
        self.assertEqual(trace_a["selected"], trace_b["selected"])
        self.assertEqual(trace_a["reason"], trace_b["reason"])

    def test_profile_is_domain_neutral(self) -> None:
        """Section 4.1: the profile exposes the DomainProfile contract fields."""
        self.assertIsInstance(PROFILE, TicTacToeProfile)
        self.assertEqual(PROFILE.name, "tictactoe")
        self.assertEqual(PROFILE.state_space, "grid")
        self.assertEqual(PROFILE.time_kind, "discrete")
        self.assertEqual(PROFILE.fail_safe, "game_over")
        self.assertEqual(len(PROFILE.action_schemas), 1)
        self.assertEqual(PROFILE.action_schemas[0].primitive, "move")

    def test_fallback_modes(self) -> None:
        """Mode graph returns the current mode (no transitions defined)."""
        self.assertEqual(fallback_modes("normal"), ["normal"])

    # ------------------------------------------------------------------
    # Blocks 2-4: domain apply_candidate / evaluate_candidate / fail-safe
    # (direct calls verify constraint enforcement that the profile provides)
    # ------------------------------------------------------------------

    def test_generate_candidates_empty_cells_only(self) -> None:
        """Only empty cells get candidate moves."""
        board = ["X", None, "O", None, None, None, None, None, None]
        world = make_world(board=board, side_to_move="X")
        cands = generate_candidates(world, "agent_X")
        target_squares = {c["square"] for c in cands}
        self.assertEqual(target_squares, {"2", "4", "5", "6", "7", "8", "9"})
        # All candidates are for side_to_move (X).
        self.assertTrue(all(c["color"] == "X" for c in cands))
        # Deterministic ordering.
        ids = [c["action_id"] for c in cands]
        self.assertEqual(ids, sorted(ids))

    def test_apply_candidate_places_mark_and_switches_side(self) -> None:
        """apply_candidate puts a mark on the cell and flips side_to_move."""
        board = ["X", None, None, None, None, None, None, None, None]
        world = make_world(board=board, side_to_move="O")
        cand = {
            "action_id": "move(O -> 5)",
            "action": "move",
            "color": "O",
            "square": "5",
            "mark_id": "mark_O_5",
            "agent_id": "agent_O",
        }
        projected = copy_world(world)
        apply_candidate(projected, cand)

        # Mark placed on square 5.
        self.assertEqual(projected.context["side_to_move"], "X")
        occ = None
        for obj in projected.objects.values():
            if obj.domain_state.get("piece_type") == "mark" and obj.domain_state.get("square") == "5":
                occ = obj.domain_state.get("color")
        self.assertEqual(occ, "O")
        # Original world untouched.
        self.assertEqual(world.context["side_to_move"], "O")

    def test_evaluate_candidate_rejects_occupied_cell(self) -> None:
        """cell_empty hard constraint rejects a move into an occupied cell."""
        board = ["X", None, None, None, None, None, None, None, None]
        world = make_world(board=board, side_to_move="O")
        cand = {
            "action_id": "move(O -> 1)",
            "action": "move",
            "color": "O",
            "square": "1",
            "agent_id": "agent_O",
        }
        projected = copy_world(world)
        with self.assertRaises(ValueError):
            apply_candidate(projected, cand)

    def test_evaluate_candidate_accepts_empty_cell(self) -> None:
        """cell_empty passes for a move into an empty cell."""
        board = ["X", None, None, None, None, None, None, None, None]
        world = make_world(board=board, side_to_move="O")
        cand = {
            "action_id": "move(O -> 5)",
            "action": "move",
            "color": "O",
            "square": "5",
            "agent_id": "agent_O",
        }
        projected = copy_world(world)
        apply_candidate(projected, cand)
        result = evaluate_candidate(projected, cand, "normal")
        self.assertTrue(result["feasible"])
        self.assertEqual(len(result["hard_violations"]), 0)

    def test_evaluate_candidate_detects_win(self) -> None:
        """win_progress soft constraint fires when a move completes a line."""
        board = ["X", "X", None, None, None, None, None, None, None]
        world = make_world(board=board, side_to_move="X")
        cand = {
            "action_id": "move(X -> 3)",
            "action": "move",
            "color": "X",
            "square": "3",
            "agent_id": "agent_X",
        }
        projected = copy_world(world)
        apply_candidate(projected, cand)
        result = evaluate_candidate(projected, cand, "normal")
        self.assertTrue(result["feasible"])
        self.assertGreater(result["soft_score"], 0.0)
        self.assertTrue(any("winning line" in v for v in result["soft_violations"]))

    def test_engine_blocks_immediate_win(self) -> None:
        """Projection sees the opponent's winning reply and blocks it."""
        board = ["O", "O", None, "X", None, None, None, "X", None]
        world = make_world(board=board, side_to_move="X")
        trace = self.engine.decide(world, PROFILE, trace_id="ttt_block")
        self.assertEqual(trace["selected"], "move(X -> 3)")

    def test_engine_takes_winning_move(self) -> None:
        """Projection takes an immediate winning move (terminal, cost 0)."""
        board = ["X", "X", None, "O", None, None, None, None, "O"]
        world = make_world(board=board, side_to_move="X")
        trace = self.engine.decide(world, PROFILE, trace_id="ttt_win")
        self.assertEqual(trace["selected"], "move(X -> 3)")
        win_cand = next(
            c for c in trace["candidates"] if c["action_id"] == "move(X -> 3)"
        )
        self.assertTrue(win_cand["feasible"])
        self.assertEqual(win_cand["cost"], 0.0)
        self.assertEqual(len(win_cand["projection"]), 1)  # terminal after the win

    def test_fail_safe_draw(self) -> None:
        """Full board, no winner -> game_over returns draw."""
        board = ["X", "O", "X", "X", "O", "O", "O", "X", "O"]
        world = make_world(board=board, side_to_move="X")
        result = game_over(world)
        self.assertTrue(result["invoked"])
        self.assertEqual(result["result"], "draw")
        self.assertIsNone(result["winner"])

    def test_fail_safe_win(self) -> None:
        """Board with a winner -> game_over returns that winner."""
        board = ["X", "X", "X", "O", "O", None, None, None, None]
        world = make_world(board=board, side_to_move="O")
        result = game_over(world)
        self.assertTrue(result["invoked"])
        self.assertEqual(result["result"], "win")
        self.assertEqual(result["winner"], "X")

    def test_find_at_risk_returns_none_when_no_threat(self) -> None:
        """find_at_risk returns None when the opponent has no immediate win."""
        board = ["X", None, None, None, None, None, None, None, None]
        world = make_world(board=board, side_to_move="O")
        self.assertIsNone(PROFILE.find_at_risk(world))

    def test_find_at_risk_returns_mark_when_opponent_about_to_win(self) -> None:
        """find_at_risk returns our mark when opponent one move from winning."""
        # O has 1,2 and can win at 3; X has a mark at 4. X is at risk.
        board = ["O", "O", None, "X", None, None, None, None, None]
        world = make_world(board=board, side_to_move="X")
        at_risk = PROFILE.find_at_risk(world)
        self.assertIsNotNone(at_risk)
        self.assertEqual(at_risk, "mark_X_4")

    # ------------------------------------------------------------------
    # Pure domain logic
    # ------------------------------------------------------------------

    def test_win_detection_logic(self) -> None:
        """has_won detects 3-in-a-row correctly."""
        world = make_world(board=["X", "X", "X", None, None, None, None, None, None])
        self.assertTrue(has_won(world, "X"))
        self.assertFalse(has_won(world, "O"))

        world2 = make_world(board=["X", "O", "X", "O", "X", "O", "X", None, None])
        self.assertTrue(has_won(world2, "X"))  # diagonal 1,5,9
        self.assertFalse(has_won(world2, "O"))

    def test_empty_cells(self) -> None:
        """empty_cells reports unoccupied squares."""
        board = ["X", None, "O", None, None, None, None, None, None]
        world = make_world(board=board)
        self.assertEqual(empty_cells(world), ["2", "4", "5", "6", "7", "8", "9"])

    def test_make_world_round_trip(self) -> None:
        """WorldState round-trips through make_world with correct context."""
        world = make_world(side_to_move="O")
        self.assertEqual(world.domain, "tictactoe")
        self.assertEqual(world.mode, "normal")
        self.assertEqual(world.context["side_to_move"], "O")
        self.assertGreaterEqual(len(world.objects), 9)

    def test_associative_chain_present(self) -> None:
        """Block 5: memory/associative index is consulted during decision."""
        world = make_world()
        trace = self.engine.decide(world, PROFILE, trace_id="ttt_mem")
        self.assertIsInstance(trace["activation_chain"], list)


if __name__ == "__main__":
    unittest.main()

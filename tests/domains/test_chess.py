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
"""Chess domain regression tests.

Covers the classical spatiotemporal rules: physical board geometry, legal
move generation (including castling/en passant/promotion), FEN metadata,
material evaluation, and fail-safe terminal detection.
"""

from __future__ import annotations

import unittest

from core.copy import copy_world
from core.engine import EngineConfig, ThoughtEngine
from core.memory import MemorySystem
from domains.chess import (
    PROFILE,
    apply_candidate,
    generate_candidates,
    make_world,
    piece_value,
    square_color,
)
from domains.chess.actions import (
    is_checkmate,
    is_insufficient_material,
    is_square_attacked,
    is_stalemate,
    legal_moves_for_piece,
    parse_fen,
    piece_at,
)
from domains.chess.constraints import (
    CONSTRAINTS,
    _count_material,
    _material_balance,
    evaluate_candidate,
)
from domains.chess.fail_safe import game_over
from domains.chess.policy import center_control
from domains.chess.reader import ChessReader


class ChessRegressionTests(unittest.TestCase):
    def test_square_geometry_and_piece_values(self) -> None:
        self.assertEqual(square_color("a1"), "dark")
        self.assertEqual(square_color("h1"), "light")
        self.assertEqual(square_color("a8"), "light")
        self.assertEqual(square_color("h8"), "dark")
        self.assertEqual(piece_value("p"), 100)
        self.assertEqual(piece_value("Q"), 900)
        board = make_world().context["board"]
        self.assertEqual(_count_material(board, "white"), 4000)
        self.assertEqual(_count_material(board, "black"), 4000)
        self.assertEqual(_material_balance(board), 0)

    def test_no_opening_book_remnants(self) -> None:
        import domains.chess.constraints as constraints

        self.assertFalse(hasattr(constraints, "OPENING_BOOK"))
        self.assertFalse(hasattr(constraints, "_opening_bonus"))
        self.assertFalse(
            any("opening" in constraint.id for constraint in CONSTRAINTS)
        )

    def test_find_at_risk_detects_attacked_piece(self) -> None:
        # Black pawn d5 attacks the white knight on e4.
        world = make_world(fen="k7/8/8/3p4/4N3/8/8/K7 w - - 0 1")
        self.assertEqual(PROFILE.find_at_risk(world), "e4")

    def test_policy_helpers(self) -> None:
        world = make_world(fen="4k3/8/8/8/8/8/8/3QK3 w - - 0 1")
        self.assertEqual(center_control(world, "white"), 0)
        world = make_world(fen="4k3/8/8/3Q4/8/8/8/4K3 w - - 0 1")
        self.assertEqual(center_control(world, "white"), 1)

    def test_legal_moves_filter_pins_and_keep_targets(self) -> None:
        # White rook e2 is pinned to its king on e1 by the black rook e8.
        board = parse_fen("k3r3/8/8/8/8/8/4R3/4K3 w - - 0 1")["board"]
        targets = legal_moves_for_piece(board, "e2", "white")
        self.assertIn("e3", targets)
        self.assertIn("e8", targets)
        self.assertNotIn("d2", targets)
        self.assertNotIn("f2", targets)
        self.assertEqual(targets, sorted(targets))

    def test_square_attack_uses_pawn_diagonals_not_forward(self) -> None:
        # White pawn e2 attacks d3/f3, not e3/e4.
        board = parse_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")["board"]
        self.assertTrue(is_square_attacked(board, "d3", "white"))
        self.assertTrue(is_square_attacked(board, "f3", "white"))
        self.assertFalse(is_square_attacked(board, "e3", "white"))
        self.assertFalse(is_square_attacked(board, "e4", "white"))

    def test_castling_candidates_and_rook_move(self) -> None:
        fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
        world = make_world(fen=fen)
        candidates = generate_candidates(
            world.context["board"], "white", None, world.context["castling_rights"]
        )
        castles = {
            c["to_square"]: c
            for c in candidates
            if c.get("promotion") in ("castle_kingside", "castle_queenside")
        }
        self.assertEqual(set(castles), {"c1", "g1"})

        projected = copy_world(world)
        apply_candidate(projected, castles["g1"])
        board = projected.context["board"]
        self.assertEqual(piece_at(board, "g1"), "K")
        self.assertEqual(piece_at(board, "f1"), "R")
        self.assertIsNone(piece_at(board, "h1"))
        self.assertFalse(
            projected.context["castling_rights"]["white_kingside"]
        )
        self.assertFalse(
            projected.context["castling_rights"]["white_queenside"]
        )

    def test_castling_not_generated_through_attacked_square(self) -> None:
        # Black rook f8 attacks f1, so kingside transit square f1 is unsafe.
        fen = "4kr2/8/8/8/8/8/8/R3K2R w KQ - 0 1"
        board = parse_fen(fen)["board"]
        candidates = generate_candidates(board, "white", None, {
            "white_kingside": True,
            "white_queenside": True,
        })
        castles = [
            c for c in candidates if c.get("promotion") in ("castle_kingside", "castle_queenside")
        ]
        castle_targets = {c["to_square"] for c in castles}
        self.assertIn("c1", castle_targets)
        self.assertNotIn("g1", castle_targets)

    def test_en_passant_requires_real_adjacent_pawn_and_captures_it(self) -> None:
        valid_fen = "8/8/8/3pP3/8/8/8/K6k w - d6 0 1"
        world = make_world(fen=valid_fen)
        self.assertEqual(world.context["en_passant_square"], "d6")
        candidates = generate_candidates(
            world.context["board"], "white", "d6", world.context["castling_rights"]
        )
        ep_move = next(c for c in candidates if c["from_square"] == "e5" and c["to_square"] == "d6")
        projected = copy_world(world)
        apply_candidate(projected, ep_move)
        board = projected.context["board"]
        self.assertEqual(piece_at(board, "d6"), "P")
        self.assertIsNone(piece_at(board, "d5"))
        self.assertEqual(projected.context["captured_piece"], "p")
        self.assertEqual(projected.context["halfmove_clock"], 0)
        self.assertIsNone(projected.context["en_passant_square"])

        # Same FEN target but no adjacent black pawn: en passant is illegal.
        invalid_fen = "8/8/8/4P3/8/8/8/K6k w - d6 0 1"
        invalid_board = parse_fen(invalid_fen)["board"]
        invalid_moves = generate_candidates(invalid_board, "white", "d6", {})
        self.assertNotIn(
            "d6",
            [c["to_square"] for c in invalid_moves if c["from_square"] == "e5"],
        )

    def test_promotion_generation_and_application(self) -> None:
        fen = "7k/P7/8/8/8/8/8/K7 w - - 0 1"
        world = make_world(fen=fen)
        candidates = generate_candidates(
            world.context["board"], "white", None, world.context["castling_rights"]
        )
        promos = [c for c in candidates if c["from_square"] == "a7"]
        self.assertEqual(
            {c["promotion"] for c in promos}, {"q", "r", "b", "n"}
        )
        queen_move = next(c for c in promos if c["promotion"] == "q")
        projected = copy_world(world)
        apply_candidate(projected, queen_move)
        self.assertEqual(piece_at(projected.context["board"], "a8"), "Q")

    def test_make_world_honors_fen_metadata(self) -> None:
        fen = "8/8/8/8/8/8/8/K6k b - - 7 42"
        world = make_world(fen=fen)
        ctx = world.context
        self.assertEqual(ctx["side_to_move"], "black")
        self.assertEqual(ctx["halfmove_clock"], 7)
        self.assertEqual(ctx["fullmove_number"], 42)
        self.assertIsNone(ctx["en_passant_square"])
        self.assertFalse(any(ctx["castling_rights"].values()))
        self.assertEqual(ctx["fen"], fen)

        # Explicit override wins over FEN metadata.
        overridden = make_world(fen=fen, side_to_move="white", fullmove_number=9)
        self.assertEqual(overridden.context["side_to_move"], "white")
        self.assertEqual(overridden.context["fullmove_number"], 9)
        self.assertEqual(overridden.context["halfmove_clock"], 7)

    def test_capture_evaluation_and_per_color_projection_tracking(self) -> None:
        fen = "4k3/8/8/8/8/3p4/4P3/4K3 w - - 0 1"
        world = make_world(fen=fen)
        move = {
            "action_id": "move(e2 -> d3)",
            "from_square": "e2",
            "to_square": "d3",
            "promotion": None,
            "piece": "P",
            "color": "white",
        }
        projected = copy_world(world)
        apply_candidate(projected, move)
        self.assertEqual(projected.context["captured_piece"], "p")
        self.assertEqual(projected.context["captured_piece_by_color"], {"white": "p"})
        evaluation = evaluate_candidate(projected, move, "normal")
        self.assertTrue(evaluation["feasible"])
        self.assertLess(evaluation["cost_breakdown"]["material"], 0.0)
        self.assertNotIn("opening", evaluation["cost_breakdown"])

        # An opponent reply must not erase our capture record.
        reply = {
            "action_id": "move(e8 -> e7)",
            "from_square": "e8",
            "to_square": "e7",
            "promotion": None,
            "piece": "K",
            "color": "black",
        }
        apply_candidate(projected, reply)
        self.assertIsNone(projected.context["captured_piece"])
        self.assertEqual(projected.context["captured_piece_by_color"]["white"], "p")
        after_reply = evaluate_candidate(projected, move, "normal")
        self.assertLess(after_reply["cost_breakdown"]["material"], 0.0)

    def test_predict_agent_action_prefers_captures(self) -> None:
        # White rook a1 can capture the black rook on a8 down the open file.
        world = make_world(fen="r3k3/8/8/8/8/8/8/R3K3 w - - 0 1")
        prediction = PROFILE.predict_agent_action(world, "agent_white")
        self.assertIsNotNone(prediction)
        self.assertEqual(prediction["from_square"], "a1")
        self.assertEqual(prediction["to_square"], "a8")
        self.assertIsNone(PROFILE.predict_agent_action(world, "agent_black"))

    def test_terminal_rules_and_fail_safe(self) -> None:
        mate_fen = "7k/6Q1/5K2/8/8/8/8/8 b - - 0 1"
        mate_world = make_world(fen=mate_fen)
        board = mate_world.context["board"]
        self.assertTrue(is_checkmate(board, "black"))
        self.assertTrue(PROFILE.is_terminal(mate_world))
        self.assertEqual(game_over(mate_world)["result"], "checkmate")

        stalemate_fen = "k7/2K5/1Q6/8/8/8/8/8 b - - 0 1"
        stalemate_world = make_world(fen=stalemate_fen)
        self.assertTrue(is_stalemate(stalemate_world.context["board"], "black"))
        self.assertEqual(game_over(stalemate_world)["result"], "stalemate")

        bare_kings = make_world(fen="8/8/8/8/8/8/8/K6k b - - 0 1")
        self.assertTrue(is_insufficient_material(bare_kings.context["board"]))
        self.assertEqual(game_over(bare_kings)["result"], "insufficient_material")

        fifty = make_world(fen="8/8/8/8/8/8/4P3/K6k w - - 100 80")
        self.assertTrue(PROFILE.is_terminal(fifty))
        self.assertEqual(game_over(fifty)["result"], "fifty_move_rule")

    def test_reader_degrades_on_malformed_input(self) -> None:
        malformed_fen = ChessReader().read("not a fen", {})
        self.assertTrue(malformed_fen.degraded)
        self.assertEqual(malformed_fen.objects, [])

        malformed_array = ChessReader().read([[None] * 8 for _ in range(3)], {})
        self.assertTrue(malformed_array.degraded)
        self.assertEqual(malformed_array.objects, [])

    def test_opponent_check_reply_not_rejected_as_illegal_self_check(self) -> None:
        # After 1. Nc3 Nc6 2. Nd5, Black has legal responses and must not throw
        # away the knight on b4 just to distract a predicted Nxc7+ check.
        world = make_world()
        for from_sq, to_sq in [("b1", "c3"), ("b8", "c6"), ("c3", "d5")]:
            apply_candidate(world, {"from_square": from_sq, "to_square": to_sq})
        engine = ThoughtEngine(
            PROFILE, MemorySystem(), EngineConfig(horizon=2, max_projections=200)
        )
        trace = engine.decide(world, PROFILE, trace_id="check_reply")
        feasible = [c for c in trace["candidates"] if c.get("feasible")]
        self.assertGreater(len(feasible), 1)
        self.assertNotEqual(trace.get("selected"), "move(c6 -> b4)")

    def test_predict_agent_action_prioritizes_checkmate_and_avoids_mate_blunder(self) -> None:
        # On 1. e4 Nf6 2. Nf3 Nxe4 3. Bc4 Nxd2 4. Ng5, White threatens Bxf7#.
        world = make_world()
        for from_sq, to_sq in [
            ("e2", "e4"),
            ("g8", "f6"),
            ("g1", "f3"),
            ("f6", "e4"),
            ("f1", "c4"),
            ("e4", "d2"),
            ("f3", "g5"),
        ]:
            apply_candidate(world, {"from_square": from_sq, "to_square": to_sq})
        engine = ThoughtEngine(
            PROFILE, MemorySystem(), EngineConfig(horizon=2, max_projections=200)
        )
        trace = engine.decide(world, PROFILE, trace_id="defend_f7")
        selected = trace.get("selected")
        self.assertIsNotNone(selected)
        cand = next(c for c in trace["candidates"] if c["action_id"] == selected)
        projected = copy_world(world)
        apply_candidate(projected, cand["parameters"])
        reply = PROFILE.predict_agent_action(projected, "agent_white")
        self.assertIsNotNone(reply)
        self.assertNotEqual((reply["from_square"], reply["to_square"]), ("c4", "f7"))

    def test_winning_checkmate_scores_zero_cost(self) -> None:
        world = make_world(fen="6k1/5ppp/8/8/8/8/8/Q5K1 w - - 0 1")
        engine = ThoughtEngine(
            PROFILE, MemorySystem(), EngineConfig(horizon=2, max_projections=200)
        )
        trace = engine.decide(world, PROFILE, trace_id="mate_in_1")
        self.assertEqual(trace.get("selected"), "move(a1 -> a8)")
        chosen = next(
            c for c in trace["candidates"] if c["action_id"] == "move(a1 -> a8)"
        )
        self.assertEqual(chosen["cost"], 0.0)

    def test_repetition_penalty_discourages_revisiting_position(self) -> None:
        world = make_world(fen="4k3/8/8/8/8/8/8/3QK3 w - - 0 1")
        apply_candidate(world, {"from_square": "d1", "to_square": "e2"})
        apply_candidate(world, {"from_square": "e8", "to_square": "d8"})
        apply_candidate(world, {"from_square": "e2", "to_square": "d1"})
        apply_candidate(world, {"from_square": "d8", "to_square": "e8"})
        # Moving Qd1 -> e2 again repeats the earlier position after d1->e2.
        projected = copy_world(world)
        move_repeat = {
            "action_id": "move(d1 -> e2)",
            "from_square": "d1",
            "to_square": "e2",
            "promotion": None,
            "piece": "Q",
            "color": "white",
        }
        apply_candidate(projected, move_repeat)
        ev = evaluate_candidate(projected, move_repeat, "normal")
        self.assertIn("positional: repeats prior position", ev["soft_violations"])

    def test_working_memory_prioritizes_kings_and_attacked_pieces(self) -> None:
        # Open h-file: queen on h1 attacks rook on h8; kings and threatened
        # h8 rook should enter working memory ahead of passive pawns.
        world = make_world(fen="4k2r/ppppppp1/8/8/8/8/PPPPPPP1/4K2Q w - - 0 1")
        engine = ThoughtEngine(
            PROFILE, MemorySystem(), EngineConfig(horizon=2, max_projections=200)
        )
        trace = engine.decide(world, PROFILE, trace_id="salience_wm")
        wm = set(trace["working_memory"])
        self.assertIn("white_K_e1", wm)
        self.assertIn("black_K_e8", wm)
        self.assertIn("black_R_h8", wm)


if __name__ == "__main__":
    unittest.main()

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
"""Chess domain configuration and DomainProfile implementation (Section 18.4).

Classical chess: no opening book, no transposition tables, no neural eval.
Thinking happens through recognition, Thought Copy projection, constraint
evaluation, and explainable trace.  The engine's horizon controls how many
plies ahead it looks (default 2: my move + opponent reply).
"""

from __future__ import annotations

from typing import Any

from core.book import ObjectBook
from core.copy import WorldState
from core.goal import Goal
from core.profile import ActionSchema, DomainProfile
from domains.chess.actions import (
    _apply_move_on_board,
    _color_of,
    _index,
    apply_candidate as _apply_candidate_impl,
    captured_piece_for_move,
    fen_from_board,
    fen_from_state,
    generate_candidates,
    is_checkmate,
    is_king_in_check,
    is_square_attacked,
    is_stalemate,
    is_terminal,
    parse_fen,
    piece_at,
)
from domains.chess.constraints import CONSTRAINTS, evaluate_candidate
from domains.chess.fail_safe import game_over
from domains.chess.modes import MODES, fallback_modes
from domains.chess.objects import (
    CHESS_PIECES,
    INDEX_TO_SQUARE,
    STARTING_FEN,
    piece_value,
)
from domains.chess.reader import ChessReader


def make_book() -> ObjectBook:
    """Build an ObjectBook with chess piece concepts."""
    from core.book import Concept

    concepts: list[Concept] = []
    for name, data in CHESS_PIECES.items():
        concepts.append(
            Concept(
                name=name,
                version=1,
                status="active",
                source="human_taught",
                class_type="object",
                signature_templates={},
                signature_valid={},
                signature_weights={},
                distance_threshold=0.3,
                min_confidence=0.5,
                properties={
                    "symbol": data["symbol"],
                    "color": data["color"],
                    "value": data["value"],
                },
                allowed_actions=["move"],
                human_rule=None,
                recognizer_spec=None,
            )
        )
    return ObjectBook(concepts)


def make_board_from_fen(fen: str = STARTING_FEN) -> list[list[str | None]]:
    """Parse a FEN into an 8x8 board array."""
    from domains.chess.actions import board_from_fen

    return board_from_fen(fen)


_UNSET: Any = object()


def make_world(
    fen: str = STARTING_FEN,
    side_to_move: Any = _UNSET,
    halfmove_clock: Any = _UNSET,
    fullmove_number: Any = _UNSET,
    en_passant_square: Any = _UNSET,
    castling_rights: Any = _UNSET,
) -> WorldState:
    """Build a chess WorldState from a FEN position.

    Metadata encoded in the FEN (side to move, castling rights, en-passant
    square, halfmove clock, fullmove number) is honored unless the caller
    explicitly passes an override.
    """
    parsed = parse_fen(fen)
    board = parsed["board"]

    if side_to_move is _UNSET or side_to_move is None:
        side_to_move = parsed["side_to_move"]
    if halfmove_clock is _UNSET or halfmove_clock is None:
        halfmove_clock = parsed["halfmove_clock"]
    if fullmove_number is _UNSET or fullmove_number is None:
        fullmove_number = parsed["fullmove_number"]
    if en_passant_square is _UNSET:
        en_passant_square = parsed["en_passant_square"]
    if castling_rights is _UNSET or castling_rights is None:
        castling_rights = parsed["castling_rights"]
    else:
        castling_rights = {
            "white_kingside": bool(castling_rights.get("white_kingside", False)),
            "white_queenside": bool(castling_rights.get("white_queenside", False)),
            "black_kingside": bool(castling_rights.get("black_kingside", False)),
            "black_queenside": bool(castling_rights.get("black_queenside", False)),
        }

    reader = ChessReader()
    result = reader.read(fen, {})
    objects = {obj.id: obj for obj in result.objects}

    canonical_fen = fen_from_state(
        board,
        side_to_move=side_to_move,
        castling_rights=castling_rights,
        en_passant_square=en_passant_square,
        halfmove_clock=halfmove_clock,
        fullmove_number=fullmove_number,
    )

    return WorldState(
        world_id="chess_0",
        parent_world_id=None,
        step=0,
        time_step=1.0,
        timestamp=0.0,
        domain="chess",
        time_model="discrete",
        mode="normal",
        objects=objects,
        agents={},
        context={
            "fen": canonical_fen,
            "side_to_move": side_to_move,
            "halfmove_clock": int(halfmove_clock),
            "fullmove_number": int(fullmove_number),
            "en_passant_square": en_passant_square,
            "castling_rights": dict(castling_rights),
            "reader_errors": result.errors,
            "board": board,
            "position_history": [f"{fen_from_board(board)} {side_to_move}"],
        },
        goals=[
            Goal(
                id="goal_checkmate",
                description="checkmate the opponent",
                mode="normal",
                created_by="domain",
                success_condition="opponent has no legal move and is in check",
            )
        ],
        constraints=list(CONSTRAINTS),
        attachments={},
    )


class ChessProfile(DomainProfile):
    """DomainProfile for chess (Section 18.4)."""

    def __init__(self) -> None:
        super().__init__(
            name="chess",
            state_schema={
                "fields": [
                    "symbol",
                    "color",
                    "square",
                    "piece_type",
                    "has_moved",
                ]
            },
            state_space="grid",
            time_kind="discrete",
            signature_channels={},
            relation_vocabulary={},
            action_schemas=[
                ActionSchema(
                    name="move",
                    primitive="move",
                    parameters={
                        "from_square": "Square",
                        "to_square": "Square",
                        "promotion": "PieceType",
                    },
                    supported_domains=["chess"],
                ),
            ],
            conflict_rules=[],
            policy_features={},
            teacher_predicates={},
            modes=dict(MODES),
            constraints=list(CONSTRAINTS),
            constraint_precedence=["legality", "king_safety", "material", "safety"],
            fail_safe="game_over",
            configuration={
                "unknown_policy": "strict",
                "budget_ms": 1000,
                "abandonment_threshold": 0.8,
                "salience_weights": {
                    "proximity": 0.0,
                    "relevance": 0.4,
                    "novelty": 0.1,
                    "threat": 0.5,
                },
            },
        )

    def make_book(self) -> ObjectBook:
        return make_book()

    def find_at_risk(self, world: WorldState) -> str | None:
        """Find a piece of the side to move that is under attack."""
        ctx = world.context or {}
        board = ctx.get("board")
        side = ctx.get("side_to_move", "white")
        if board is None:
            return None
        opponent = "black" if side == "white" else "white"
        for rank in range(8):
            for file in range(8):
                square = INDEX_TO_SQUARE[_index(file, rank)]
                symbol = piece_at(board, square)
                if symbol is not None and _color_of(symbol) == side:
                    if is_square_attacked(board, square, opponent):
                        return square
        return None

    def generate_candidates(
        self, world: WorldState, agent_id: str
    ) -> list[dict[str, Any]]:
        ctx = world.context or {}
        board = ctx.get("board")
        side = ctx.get("side_to_move", "white")
        ep = ctx.get("en_passant_square")
        cr = ctx.get("castling_rights", {})
        if board is None:
            return []
        return generate_candidates(board, side, ep, cr)

    def fallback_modes(self, current_mode: str) -> list[str]:
        return fallback_modes(current_mode)

    def evaluate_candidate(
        self, projected: WorldState, candidate: dict[str, Any], mode: str
    ) -> dict[str, Any]:
        return evaluate_candidate(projected, candidate, mode)

    def apply_candidate(self, world: WorldState, candidate: dict[str, Any]) -> None:
        """Apply a move to the Thought Copy (mutates copy only)."""
        _apply_candidate_impl(world, candidate)

    def invoke_fail_safe(self, world: WorldState) -> dict[str, Any]:
        return game_over(world)

    def active_agent_ids(self, world: WorldState) -> list[str]:
        """The side to move acts on the next projection step."""
        side = (world.context or {}).get("side_to_move", "white")
        return [f"agent_{side}"]

    def predict_agent_action(
        self, world: WorldState, agent_id: str
    ) -> dict[str, Any] | None:
        """Deterministic opponent reply during projection.

        Picks captures first (highest value), then checks, then first
        deterministic move.
        """
        ctx = world.context or {}
        board = ctx.get("board")
        side = ctx.get("side_to_move", "white")
        ep = ctx.get("en_passant_square")
        cr = ctx.get("castling_rights", {})
        if board is None:
            return None
        if agent_id != f"agent_{side}":
            return None
        cands = generate_candidates(board, side, ep, cr)
        if not cands:
            return None
        opponent = "black" if side == "white" else "white"

        def _priority(c: dict[str, Any]) -> tuple[int, int, int, int, int]:
            captured = captured_piece_for_move(
                board, c["from_square"], c["to_square"], ep
            )
            new_board = _apply_move_on_board(
                board,
                c["from_square"],
                c["to_square"],
                c.get("promotion"),
                ep,
            )
            mate_flag = 1 if is_checkmate(new_board, opponent) else 0
            check_flag = 1 if is_king_in_check(new_board, opponent) else 0
            attacked = is_square_attacked(new_board, c["to_square"], opponent)
            moved_val = piece_value(c.get("piece"))
            if captured is not None and _color_of(captured) != side:
                capture_value = piece_value(captured)
                net_capture = (
                    capture_value - moved_val if attacked else capture_value
                )
                if net_capture > 0:
                    tier = 3
                elif net_capture == 0:
                    tier = 2
                else:
                    tier = -1
            else:
                capture_value = 0
                net_capture = -moved_val if attacked else 0
                if check_flag and not attacked:
                    tier = 1
                elif not attacked:
                    tier = 0
                else:
                    tier = -1
            return (mate_flag, tier, net_capture, capture_value, check_flag)

        return max(cands, key=_priority)

    def is_terminal(self, world: WorldState) -> bool:
        ctx = world.context or {}
        board = ctx.get("board")
        side = ctx.get("side_to_move", "white")
        if board is None:
            return False
        return is_terminal(
            board,
            side,
            ctx.get("en_passant_square"),
            ctx.get("castling_rights"),
            halfmove_clock=ctx.get("halfmove_clock", 0),
        )

    def constraint_is_hard(self, constraint: Any, mode: str) -> bool:
        return bool(getattr(constraint, "hard", True))

    def conflict_is_hard(self, conflict_event: Any, mode: str) -> bool:
        severity = (
            conflict_event.get("severity", "hard")
            if isinstance(conflict_event, dict)
            else getattr(conflict_event, "severity", "hard")
        )
        return severity == "hard"

    def goal_deadline_exceeded(self, goal: Any, candidate: dict[str, Any]) -> bool:
        return False


def _piece_type_of(symbol: str | None) -> str | None:
    if symbol is None:
        return None
    return symbol.upper()


PROFILE = ChessProfile()

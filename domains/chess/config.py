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
    _index_to_file_rank,
    fen_from_board,
    generate_candidates,
    is_checkmate,
    is_king_in_check,
    is_stalemate,
    is_terminal,
    piece_at,
    reader_objects,
)
from domains.chess.constraints import CONSTRAINTS, evaluate_candidate
from domains.chess.fail_safe import game_over
from domains.chess.modes import MODES, fallback_modes
from domains.chess.objects import CHESS_PIECES, INDEX_TO_SQUARE, STARTING_FEN, square_to_index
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


def make_world(
    fen: str = STARTING_FEN,
    side_to_move: str = "white",
    halfmove_clock: int = 0,
    fullmove_number: int = 1,
    en_passant_square: str | None = None,
    castling_rights: dict[str, bool] | None = None,
) -> WorldState:
    """Build a chess WorldState from a FEN position."""
    reader = ChessReader()
    result = reader.read(fen, {})
    objects = {obj.id: obj for obj in result.objects}

    if castling_rights is None:
        castling_rights = {
            "white_kingside": True,
            "white_queenside": True,
            "black_kingside": True,
            "black_queenside": True,
        }

    board = make_board_from_fen(fen)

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
            "fen": fen,
            "side_to_move": side_to_move,
            "halfmove_clock": halfmove_clock,
            "fullmove_number": fullmove_number,
            "en_passant_square": en_passant_square,
            "castling_rights": castling_rights,
            "reader_errors": result.errors,
            "board": board,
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
        ctx = world.context or {}
        board = ctx.get("board")
        if board is None:
            return
        from_sq = candidate["from_square"]
        to_sq = candidate["to_square"]
        promotion = candidate.get("promotion")
        ep = ctx.get("en_passant_square")

        # Capture the piece being taken (if any) before applying.
        captured_piece = piece_at(board, to_sq)

        new_board = _apply_move_on_board(board, from_sq, to_sq, promotion, ep)

        # Update en passant: set only if pawn moved two squares.
        new_ep: str | None = None
        symbol = piece_at(new_board, to_sq)
        if symbol is not None and _piece_type_of(symbol) == "P":
            from_file, from_rank = _index_to_file_rank(
                square_to_index(from_sq)
            )
            to_file, to_rank = _index_to_file_rank(square_to_index(to_sq))
            if abs(to_rank - from_rank) == 2:
                new_ep = INDEX_TO_SQUARE[_index(to_file, (from_rank + to_rank) // 2)]

        # Update castling rights: king/rook movement forfeits castling.
        new_cr = dict(ctx.get("castling_rights", {}))
        color = ctx.get("side_to_move", "white")
        if symbol is not None:
            ptype = _piece_type_of(symbol)
            if ptype == "K":
                new_cr[f"{color}_kingside"] = False
                new_cr[f"{color}_queenside"] = False
            elif ptype == "R":
                from_file, _ = _index_to_file_rank(square_to_index(from_sq))
                if from_file == 0:
                    new_cr[f"{color}_queenside"] = False
                elif from_file == 7:
                    new_cr[f"{color}_kingside"] = False

        ctx["board"] = new_board
        ctx["side_to_move"] = "black" if color == "white" else "white"
        ctx["fen"] = fen_from_board(new_board)
        ctx["en_passant_square"] = new_ep
        ctx["castling_rights"] = new_cr
        ctx["captured_piece"] = captured_piece
        ctx["halfmove_clock"] = ctx.get("halfmove_clock", 0) + 1
        if symbol is not None and _piece_type_of(symbol) in ("P",):
            ctx["halfmove_clock"] = 0
        if ctx["side_to_move"] == "white":
            ctx["fullmove_number"] = ctx.get("fullmove_number", 1) + 1
        world.objects = {obj.id: obj for obj in reader_objects(new_board)}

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

        Picks captures first, then checks, then first deterministic move.
        """
        ctx = world.context or {}
        board = ctx.get("board")
        side = ctx.get("side_to_move", "white")
        ep = ctx.get("en_passant_square")
        cr = ctx.get("castling_rights", {})
        if board is None:
            return None
        cands = generate_candidates(board, side, ep, cr)
        if not cands:
            return None

        def _capture_score(c: dict[str, Any]) -> int:
            s = 0
            to_piece = piece_at(
                _apply_move_on_board(
                    board,
                    c["from_square"],
                    c["to_square"],
                    c.get("promotion"),
                    ep,
                ),
                c["to_square"],
            )
            if to_piece is not None and _color_of(to_piece) != side:
                s += 10
            return s

        cands.sort(key=_capture_score, reverse=True)
        return cands[0]

    def is_terminal(self, world: WorldState) -> bool:
        ctx = world.context or {}
        board = ctx.get("board")
        side = ctx.get("side_to_move", "white")
        if board is None:
            return False
        return is_terminal(board, side)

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

"""Chess board reader (Section 5.1).

Converts a board array into piece objects. No vision, no neural networks —
a symbolic reader for a discrete grid domain. The visual reader pipeline
(Section 5.2) is a later phase.
"""

from typing import Any

from core.reader import PerceptionPlugin, PerceptionResult
from domains.chess.objects import build_objects

# Standard starting position.
DEFAULT_BOARD: list[dict[str, Any]] = [
    {"id": "white_rook_a1", "type": "rook", "color": "white", "square": "a1", "has_moved": False},
    {"id": "white_knight_b1", "type": "knight", "color": "white", "square": "b1", "has_moved": False},
    {"id": "white_bishop_c1", "type": "bishop", "color": "white", "square": "c1", "has_moved": False},
    {"id": "white_queen_d1", "type": "queen", "color": "white", "square": "d1", "has_moved": False},
    {"id": "white_king_e1", "type": "king", "color": "white", "square": "e1", "has_moved": False},
    {"id": "white_bishop_f1", "type": "bishop", "color": "white", "square": "f1", "has_moved": False},
    {"id": "white_knight_g1", "type": "knight", "color": "white", "square": "g1", "has_moved": False},
    {"id": "white_rook_h1", "type": "rook", "color": "white", "square": "h1", "has_moved": False},
    {"id": "white_pawn_a2", "type": "pawn", "color": "white", "square": "a2", "has_moved": False},
    {"id": "white_pawn_b2", "type": "pawn", "color": "white", "square": "b2", "has_moved": False},
    {"id": "white_pawn_c2", "type": "pawn", "color": "white", "square": "c2", "has_moved": False},
    {"id": "white_pawn_d2", "type": "pawn", "color": "white", "square": "d2", "has_moved": False},
    {"id": "white_pawn_e2", "type": "pawn", "color": "white", "square": "e2", "has_moved": False},
    {"id": "white_pawn_f2", "type": "pawn", "color": "white", "square": "f2", "has_moved": False},
    {"id": "white_pawn_g2", "type": "pawn", "color": "white", "square": "g2", "has_moved": False},
    {"id": "white_pawn_h2", "type": "pawn", "color": "white", "square": "h2", "has_moved": False},
    {"id": "black_rook_a8", "type": "rook", "color": "black", "square": "a8", "has_moved": False},
    {"id": "black_knight_b8", "type": "knight", "color": "black", "square": "b8", "has_moved": False},
    {"id": "black_bishop_c8", "type": "bishop", "color": "black", "square": "c8", "has_moved": False},
    {"id": "black_queen_d8", "type": "queen", "color": "black", "square": "d8", "has_moved": False},
    {"id": "black_king_e8", "type": "king", "color": "black", "square": "e8", "has_moved": False},
    {"id": "black_bishop_f8", "type": "bishop", "color": "black", "square": "f8", "has_moved": False},
    {"id": "black_knight_g8", "type": "knight", "color": "black", "square": "g8", "has_moved": False},
    {"id": "black_rook_h8", "type": "rook", "color": "black", "square": "h8", "has_moved": False},
    {"id": "black_pawn_a7", "type": "pawn", "color": "black", "square": "a7", "has_moved": False},
    {"id": "black_pawn_b7", "type": "pawn", "color": "black", "square": "b7", "has_moved": False},
    {"id": "black_pawn_c7", "type": "pawn", "color": "black", "square": "c7", "has_moved": False},
    {"id": "black_pawn_d7", "type": "pawn", "color": "black", "square": "d7", "has_moved": False},
    {"id": "black_pawn_e7", "type": "pawn", "color": "black", "square": "e7", "has_moved": False},
    {"id": "black_pawn_f7", "type": "pawn", "color": "black", "square": "f7", "has_moved": False},
    {"id": "black_pawn_g7", "type": "pawn", "color": "black", "square": "g7", "has_moved": False},
    {"id": "black_pawn_h7", "type": "pawn", "color": "black", "square": "h7", "has_moved": False},
]

DEFAULT_SQUARES = [
    f"{file}{rank}" for rank in range(1, 9) for file in "abcdefgh"
]


class ChessReader(PerceptionPlugin):
    name = "chess_board_reader"
    version = "0.1"
    modalities = ["structured"]
    supported_domains = ["chess"]

    def read(self, raw_input: Any, context: dict[str, Any]) -> PerceptionResult:
        pieces = raw_input if raw_input is not None else DEFAULT_BOARD
        squares = context.get("squares", DEFAULT_SQUARES)
        try:
            objects = build_objects(pieces, squares)
        except Exception as exc:  # plugin failures degrade the frame (Section 5.1)
            return PerceptionResult(
                frame_id="frame_0",
                timestamp=0.0,
                objects=[],
                degraded=True,
                errors=[str(exc)],
            )
        return PerceptionResult(
            frame_id="frame_0",
            timestamp=0.0,
            objects=list(objects.values()),
            degraded=False,
            errors=[],
        )

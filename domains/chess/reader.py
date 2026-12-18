"""Chess reader plugin (Section 5.1).

Reads a FEN string or an 8x8 board array into Object records.  Each piece
becomes an Object with domain_state {symbol, color, square, piece_type,
has_moved}.  Degraded on malformed FEN.
"""

from __future__ import annotations

from typing import Any

from core.object import Object
from core.reader import PerceptionPlugin, PerceptionResult

from domains.chess.actions import VALID_PIECE_SYMBOLS, board_from_fen, piece_at
from domains.chess.objects import CHESS_PIECES, INDEX_TO_SQUARE, SQUARE_NAMES, square_to_index


class ChessReader(PerceptionPlugin):
    name = "chess_reader"
    version = "1.0"
    modalities = ["fen", "array"]
    supported_domains = ["chess"]

    def read(self, raw_input: Any, context: dict[str, Any]) -> PerceptionResult:
        errors: list[str] = []
        degraded = False

        fen: str | None = None
        if isinstance(raw_input, str):
            fen = raw_input
        elif isinstance(raw_input, dict) and "fen" in raw_input:
            fen = str(raw_input["fen"])
        elif isinstance(raw_input, list):
            # 8x8 array; convert to FEN-like
            fen = None
        else:
            fen = None

        board: list[list[str | None]] | None = None
        if fen is not None:
            try:
                from domains.chess.actions import board_from_fen

                board = board_from_fen(fen)
            except Exception as exc:
                degraded = True
                errors.append(f"fen parse error: {exc}")
                board = [[None] * 8 for _ in range(8)]
        elif isinstance(raw_input, list):
            valid_shape = (
                len(raw_input) == 8
                and all(isinstance(row, (list, tuple)) and len(row) == 8 for row in raw_input)
            )
            if valid_shape and all(
                cell is None or (isinstance(cell, str) and cell in VALID_PIECE_SYMBOLS)
                for row in raw_input
                for cell in row
            ):
                board = [list(row) for row in raw_input]
            else:
                degraded = True
                errors.append("array parse error: expected an 8x8 board of piece symbols")
                board = [[None] * 8 for _ in range(8)]
        else:
            # Default starting position.
            from domains.chess.actions import board_from_fen

            board = board_from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")

        objects: list[Object] = []
        for rank in range(8):
            for file in range(8):
                symbol = board[rank][file]
                if symbol is None:
                    continue
                square = INDEX_TO_SQUARE[file + rank * 8]
                color = "white" if symbol.isupper() else "black"
                ptype = symbol.upper()
                piece_name = f"{color}_{ptype.lower()}"
                concept_name = f"{color}_{ptype}"
                obj = Object(
                    id=f"{color}_{ptype}_{square}",
                    class_name=concept_name,
                    class_type="object",
                    agent_id=f"agent_{color}",
                    domain_state={
                        "symbol": symbol,
                        "color": color,
                        "square": square,
                        "piece_type": ptype.lower(),
                        "has_moved": False,
                        # Spaciotemporal physics: board coordinates for generic
                        # proximity-based salience (Section 4.2, Section 8.9).
                        "position": [float(file), float(rank)],
                    },
                    signature={},
                    signature_valid={},
                    space={"position": [float(file), float(rank)]},
                    kinematics=None,
                    material=None,
                    relations={},
                    actions_allowed=["move"],
                    salience=0.0,
                    recognition_confidence=1.0,
                    state="KNOWN",
                    intentions=[],
                    memory_links=[],
                    constraints=[],
                    attachments=[],
                    metadata={},
                    last_accessed=0.0,
                )
                objects.append(obj)

        return PerceptionResult(
            frame_id="chess_frame",
            timestamp=0.0,
            objects=objects,
            degraded=degraded,
            errors=errors,
        )


# For direct FEN reading without the plugin wrapper.
def read_fen(fen: str) -> list[Object]:
    """Convenience: read a FEN into Object records."""
    reader = ChessReader()
    return reader.read(fen, {}).objects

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
"""Chess reader plugin (Section 5.1).

Reads a FEN string or an 8x8 board array into Object records.  Each piece
becomes an Object with domain_state {symbol, color, square, piece_type,
has_moved}.  Degraded on malformed FEN.
"""

from __future__ import annotations

from typing import Any

from core.object import Object
from core.reader import PerceptionPlugin, PerceptionResult

from domains.chess.actions import (
    VALID_PIECE_SYMBOLS,
    board_from_fen,
    reader_objects,
)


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
            board = board_from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")

        objects = reader_objects(board)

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

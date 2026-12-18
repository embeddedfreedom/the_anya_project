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
"""Chess piece definitions and starting position (Section 16)."""

from typing import Any

# Piece symbols: (symbol, color, value)
# Value is used for material-balance soft constraints.
PIECE_VALUES: dict[str, int] = {
    "P": 100,  # pawn
    "N": 320,  # knight
    "B": 330,  # bishop
    "R": 500,  # rook
    "Q": 900,  # queen
    "K": 0,    # king (infinite value; king safety is a hard constraint)
}

# Standard FEN starting position.
STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

# Default 8x8 board array (rank 8 first, file a first).
# None = empty, "P" = white pawn, "p" = black pawn, etc.
DEFAULT_BOARD: list[list[str | None]] = [
    ["r", "n", "b", "q", "k", "b", "n", "r"],  # rank 8
    ["p", "p", "p", "p", "p", "p", "p", "p"],  # rank 7
    [None] * 8,                                # rank 6
    [None] * 8,                                # rank 5
    [None] * 8,                                # rank 4
    [None] * 8,                                # rank 3
    ["P", "P", "P", "P", "P", "P", "P", "P"],  # rank 2
    ["R", "N", "B", "Q", "K", "B", "N", "R"],  # rank 1
]

# Algebraic square names in board order (rank 8 down to 1, file a to h).
SQUARE_NAMES: list[str] = []
for rank in range(7, -1, -1):          # 8 -> 1
    for file in range(8):              # a -> h
        SQUARE_NAMES.append(f"{chr(ord('a') + file)}{rank + 1}")

# Map square name -> index 0..63 in board order (a8=0, ..., h8=7, ..., a1=56, ..., h1=63).
SQUARE_TO_INDEX: dict[str, int] = {sq: i for i, sq in enumerate(SQUARE_NAMES)}

# Map index -> square name.
INDEX_TO_SQUARE: dict[int, str] = {i: sq for i, sq in enumerate(SQUARE_NAMES)}


def square_to_index(square: str) -> int:
    """Convert algebraic square (e.g. ``"e4"``) to board index 0..63."""
    if square not in SQUARE_TO_INDEX:
        raise ValueError(f"invalid square: {square!r}")
    return SQUARE_TO_INDEX[square]


def index_to_square(index: int) -> str:
    """Convert board index 0..63 to algebraic square name."""
    if index < 0 or index > 63:
        raise ValueError(f"invalid index: {index}")
    return INDEX_TO_SQUARE[index]


def square_color(square: str) -> str:
    """Return ``"light"`` or ``"dark"`` for a square (a1 is dark)."""
    index = square_to_index(square)
    file = index % 8
    rank = index // 8
    return "light" if (file + rank) % 2 == 0 else "dark"


def piece_value(symbol: str | None) -> int:
    """Centipawn value for a piece symbol (either color)."""
    if symbol is None:
        return 0
    return PIECE_VALUES.get(symbol.upper(), 0)


# Piece definitions used by the Object Book reader.
CHESS_PIECES: dict[str, dict[str, Any]] = {
    "white_pawn": {"symbol": "P", "color": "white", "value": 100},
    "white_knight": {"symbol": "N", "color": "white", "value": 320},
    "white_bishop": {"symbol": "B", "color": "white", "value": 330},
    "white_rook": {"symbol": "R", "color": "white", "value": 500},
    "white_queen": {"symbol": "Q", "color": "white", "value": 900},
    "white_king": {"symbol": "K", "color": "white", "value": 0},
    "black_pawn": {"symbol": "p", "color": "black", "value": 100},
    "black_knight": {"symbol": "n", "color": "black", "value": 320},
    "black_bishop": {"symbol": "b", "color": "black", "value": 330},
    "black_rook": {"symbol": "r", "color": "black", "value": 500},
    "black_queen": {"symbol": "q", "color": "black", "value": 900},
    "black_king": {"symbol": "k", "color": "black", "value": 0},
}

# Direction vectors: (file_delta, rank_delta).
ORTHOGONAL = [(1, 0), (-1, 0), (0, 1), (0, -1)]
DIAGONAL = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
ALL_DIRECTIONS = ORTHOGONAL + DIAGONAL
KNIGHT_MOVES = [(1, 2), (1, -2), (-1, 2), (-1, -2),
                (2, 1), (2, -1), (-2, 1), (-2, -1)]
KING_MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1),
              (1, 1), (1, -1), (-1, 1), (-1, -1)]
PAWN_FORWARD = {"white": (0, -1), "black": (0, 1)}
PAWN_CAPTURE = {"white": [(1, -1), (-1, -1)], "black": [(1, 1), (-1, 1)]}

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
"""Chess domain for ANYA (Section 18).

Spatiotemporal rules:

- **Spatial:** pieces occupy squares (a1-h8). Sliding pieces (rook, bishop,
  queen) cannot jump over intervening pieces; knights jump; kings move one
  square in any direction.  Distance is measured in squares; line of sight is
  geometric.
- **Temporal:** chess is alternating (turn-based).  Each candidate is
  projected on a Thought Copy: my move (step 1) → opponent's best reply
  (step 2) → position evaluated.  The engine's horizon controls how many
  plies ahead it thinks.  King safety is temporal: a move that leaves the
  own king capturable on the opponent's reply is illegal.

No neural networks, no learned weights, no gradients.  Pure deterministic
rule-based move generation and constraint evaluation.
"""

from domains.chess.actions import (
    apply_candidate,
    empty_squares,
    generate_candidates,
    is_checkmate,
    is_stalemate,
    is_square_attacked,
    legal_moves_for_piece,
    reader_objects,
)
from domains.chess.config import ChessProfile, make_book, make_world, PROFILE
from domains.chess.constraints import CONSTRAINTS, evaluate_candidate
from domains.chess.fail_safe import game_over
from domains.chess.modes import MODES, fallback_modes
from domains.chess.objects import (
    CHESS_PIECES,
    INDEX_TO_SQUARE,
    STARTING_FEN,
    index_to_square,
    piece_value,
    square_color,
    square_to_index,
)
from domains.chess.reader import ChessReader
from domains.chess.objects import DEFAULT_BOARD

__all__ = [
    "PROFILE",
    "ChessProfile",
    "ChessReader",
    "make_book",
    "make_world",
    "apply_candidate",
    "generate_candidates",
    "evaluate_candidate",
    "game_over",
    "is_checkmate",
    "is_stalemate",
    "is_square_attacked",
    "legal_moves_for_piece",
    "square_to_index",
    "index_to_square",
    "square_color",
    "piece_value",
    "empty_squares",
    "STARTING_FEN",
    "CHESS_PIECES",
    "DEFAULT_BOARD",
    "MODES",
    "fallback_modes",
]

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
"""Tic-Tac-Toe reference profile (Section 18.4).

A simple game domain proving ANYA's five blocks are domain-neutral:
- Reader: 3x3 board array -> mark/cell objects with domain_state.
- Actions: place a mark on an empty cell (``move`` primitive).
- Constraints: cell must be empty, turn ownership, win detected.
- Modes: normal.
- Fail-safe: game over (win or draw), no illegal move emitted.
- No neural networks, no LLMs, no learned embeddings, no gradient training.
  Classical symbolic recognition only.
"""

from domains.tictactoe.config import (
    PROFILE,
    TicTacToeProfile,
    make_book,
    make_world,
)
from domains.tictactoe.reader import TicTacToeReader

__all__ = [
    "PROFILE",
    "TicTacToeProfile",
    "TicTacToeReader",
    "make_book",
    "make_world",
]

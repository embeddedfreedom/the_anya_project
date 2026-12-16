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

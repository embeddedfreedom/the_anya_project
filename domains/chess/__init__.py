"""Chess reference profile (Section 18.4).

Classical, domain-neutral chess on top of ANYA's five blocks:
- Board array reader → piece objects with position, color, type.
- Exact token concepts (pawn, knight, bishop, rook, queen, king).
- Move action schema with legality constraints (king not in check, etc.).
- Modes: normal, time_pressure.
- Fail-safe: flag/resign with reason, no illegal move emitted.
- No alpha-beta, no transposition tables, no opening book, no tablebases.
  Thinking happens through recognition + Thought Copy projection + trace.
"""

from domains.chess.config import (
    PROFILE,
    ChessProfile,
    make_book,
    make_world,
)
from domains.chess.reader import ChessReader

__all__ = [
    "PROFILE",
    "ChessProfile",
    "ChessReader",
    "make_book",
    "make_world",
]

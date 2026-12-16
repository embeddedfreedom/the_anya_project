"""Go reference profile (Section 18.4).

Classical Go on top of ANYA's five blocks:
- Board grid reader → stone objects with position, color.
- Move action: place stone on empty intersection.
- Constraints: ko rule (no immediate repetition), suicide, capture.
- Modes: normal, byoyomi.
- Fail-safe: pass if legal, otherwise resign.
- No alpha-beta, no transposition tables, no opening book, no tablebases.
"""

from domains.go.config import (
    PROFILE,
    GoProfile,
    make_book,
    make_world,
)
from domains.go.reader import GoReader

__all__ = [
    "PROFILE",
    "GoProfile",
    "GoReader",
    "make_book",
    "make_world",
]

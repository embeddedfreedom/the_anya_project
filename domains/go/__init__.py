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

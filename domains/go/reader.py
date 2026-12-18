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
"""Go board reader (Section 5.1).

Converts a grid of stone placements into stone objects. Symbolic reader
for a discrete grid domain.
"""

from typing import Any

from core.reader import PerceptionPlugin, PerceptionResult
from domains.go.objects import build_objects

DEFAULT_STONES: list[dict[str, Any]] = []

BOARD_SIZE = 19
DEFAULT_INTERSECTIONS = [
    f"{chr(ord('a') + c)}{r + 1}"
    for r in range(BOARD_SIZE)
    for c in range(BOARD_SIZE)
]


class GoReader(PerceptionPlugin):
    name = "go_board_reader"
    version = "0.1"
    modalities = ["structured"]
    supported_domains = ["go"]

    def read(self, raw_input: Any, context: dict[str, Any]) -> PerceptionResult:
        stones = raw_input if raw_input is not None else DEFAULT_STONES
        intersections = context.get("intersections", DEFAULT_INTERSECTIONS)
        try:
            objects = build_objects(stones, intersections)
        except Exception as exc:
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

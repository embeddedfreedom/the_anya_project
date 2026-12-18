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
"""Tic-Tac-Toe board reader (Section 5.1).

Converts a 3x3 board array into mark/cell objects. Symbolic reader for a
discrete grid domain — no vision, no neural networks.
"""

from typing import Any

from core.reader import PerceptionPlugin, PerceptionResult
from domains.tictactoe.objects import build_objects, POSITIONS

# Empty starting board: 9 cells, all empty.
DEFAULT_BOARD: list[str | None] = [None] * 9


class TicTacToeReader(PerceptionPlugin):
    name = "tictactoe_board_reader"
    version = "0.1"
    modalities = ["structured"]
    supported_domains = ["tictactoe"]

    def read(self, raw_input: Any, context: dict[str, Any]) -> PerceptionResult:
        board = raw_input if raw_input is not None else DEFAULT_BOARD
        if len(board) != 9:
            return PerceptionResult(
                frame_id="frame_0",
                timestamp=0.0,
                objects=[],
                degraded=True,
                errors=["board must have exactly 9 cells"],
            )
        try:
            objects = build_objects(board)
        except Exception as exc:  # plugin failures degrade the frame (Section 5.1)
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

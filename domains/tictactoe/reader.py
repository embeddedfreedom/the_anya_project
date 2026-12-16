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

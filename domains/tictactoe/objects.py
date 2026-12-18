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
"""Tic-Tac-Toe object classes and construction (Section 18.4).

Marks (X/O) are actors with ``actions_allowed=["move"]``; cells are passive
context facts. Pure symbolic representation — no signatures, no neural nets.
"""

from typing import Any

from core.book import Concept
from core.object import Object

POSITIONS = [str(n) for n in range(1, 10)]
MARKS = ["X", "O"]

# Grid coordinates (file, rank) for each square 1..9 on the 3x3 board.
# Position 1 is top-left; position 9 is bottom-right.  This is the domain's
# spaciotemporal physics — the physical layout on which the game rules layer.
POSITION_TO_COORD: dict[str, tuple[float, float]] = {}
for idx, pos in enumerate(POSITIONS):
    file = idx % 3      # 0, 1, 2 (left to right)
    rank = idx // 3     # 0, 1, 2 (top to bottom)
    POSITION_TO_COORD[pos] = (float(file), float(rank))

OBJECT_CLASSES = [
    Concept(
        name="mark",
        source="human_taught",
        class_type="object",
        allowed_actions=["move"],
    ),
    Concept(
        name="cell",
        source="human_taught",
        class_type="context_fact",
        allowed_actions=[],
    ),
]


def make_mark_object(
    mark_id: str,
    color: str,
    square: str,
    has_moved: bool = False,
) -> Object:
    return Object(
        id=mark_id,
        class_name="mark",
        class_type="object",
        agent_id="agent_" + color,
        domain_state={
            "piece_type": "mark",
            "color": color,
            "square": square,
            "has_moved": has_moved,
        },
        # Spaciotemporal physics: grid coordinates of this square.
        space={"position": list(POSITION_TO_COORD[square])},
        kinematics=None,
        material=None,
        relations={},
        actions_allowed=["move"],
        salience=0.0,
        recognition_confidence=1.0,
        state="KNOWN",
        intentions=[],
        memory_links=[],
        constraints=[],
        attachments=[],
        metadata={},
        last_accessed=0.0,
    )


def make_cell_object(square: str, occupied: bool = False, by: str | None = None) -> Object:
    return Object(
        id="cell_" + square,
        class_name="cell",
        class_type="context_fact",
        domain_state={
            "square": square,
            "occupied": occupied,
            "by": by,
        },
        # Spaciotemporal physics: grid coordinates of this cell.
        space={"position": list(POSITION_TO_COORD[square])},
        kinematics=None,
        material=None,
        relations={},
        actions_allowed=[],
        salience=0.0,
        recognition_confidence=1.0,
        state="KNOWN",
        intentions=[],
        memory_links=[],
        constraints=[],
        attachments=[],
        metadata={},
        last_accessed=0.0,
    )


def build_objects(
    board: list[str | None],
) -> dict[str, Object]:
    """Build mark objects for X/O and cell objects for all 9 positions.

    ``board`` is a length-9 list where each entry is ``"X"``, ``"O"``, or
    ``None`` (empty). Index 0 = position "1", index 8 = position "9".
    """
    objects: dict[str, Object] = {}
    for idx, entry in enumerate(board):
        square = str(idx + 1)
        if entry in MARKS:
            obj = make_mark_object(
                mark_id=f"mark_{entry}_{square}",
                color=entry,
                square=square,
                has_moved=True,
            )
            objects[obj.id] = obj
        # Every position gets a cell context fact (passive, for relations).
        cell = make_cell_object(
            square=square,
            occupied=(entry is not None),
            by=entry,
        )
        objects[cell.id] = cell
    return objects

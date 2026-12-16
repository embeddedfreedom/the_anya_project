"""Tic-Tac-Toe object classes and construction (Section 18.4).

Marks (X/O) are actors with ``actions_allowed=["move"]``; cells are passive
context facts. Pure symbolic representation — no signatures, no neural nets.
"""

from typing import Any

from core.book import Concept
from core.object import Object

POSITIONS = [str(n) for n in range(1, 10)]
MARKS = ["X", "O"]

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
        actions_allowed=["move"],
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
        actions_allowed=[],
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

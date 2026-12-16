"""Chess object classes and object construction (Section 18.4).

Pieces are objects with position (square), color, type, and domain_state.
No neural networks, no learned embeddings — pure symbolic representation.
"""

from typing import Any

from core.book import Concept
from core.object import Object

PIECE_TYPES = ["pawn", "knight", "bishop", "rook", "queen", "king"]
COLORS = ["white", "black"]

OBJECT_CLASSES = [
    Concept(
        name="piece",
        source="human_taught",
        class_type="object",
        allowed_actions=["move"],
    ),
    Concept(
        name="square",
        source="human_taught",
        class_type="context_fact",
        allowed_actions=[],
    ),
]


def make_piece_object(
    piece_id: str,
    piece_type: str,
    color: str,
    square: str,
    has_moved: bool = False,
) -> Object:
    return Object(
        id=piece_id,
        class_name="piece",
        class_type="object",
        domain_state={
            "piece_type": piece_type,
            "color": color,
            "square": square,
            "has_moved": has_moved,
        },
        actions_allowed=["move"],
    )


def make_square_object(square: str) -> Object:
    return Object(
        id=square,
        class_name="square",
        class_type="context_fact",
        domain_state={"square": square},
        actions_allowed=[],
    )


def build_objects(
    pieces: list[dict[str, Any]],
    squares: list[str],
) -> dict[str, Object]:
    objects: dict[str, Object] = {}
    for p in pieces:
        obj = make_piece_object(
            piece_id=p["id"],
            piece_type=p["type"],
            color=p["color"],
            square=p["square"],
            has_moved=p.get("has_moved", False),
        )
        objects[obj.id] = obj
    for square in squares:
        obj = make_square_object(square)
        objects[obj.id] = obj
    return objects

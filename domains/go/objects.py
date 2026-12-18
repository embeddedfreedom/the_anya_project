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
"""Go object classes (Section 18.4).

Stones are objects with position (intersection) and color.
"""

from typing import Any

from core.book import Concept
from core.object import Object

OBJECT_CLASSES = [
    Concept(
        name="stone",
        source="human_taught",
        class_type="object",
        allowed_actions=["move"],
    ),
    Concept(
        name="intersection",
        source="human_taught",
        class_type="context_fact",
        allowed_actions=[],
    ),
]


def make_stone_object(
    stone_id: str,
    color: str,
    point: str,
) -> Object:
    return Object(
        id=stone_id,
        class_name="stone",
        class_type="object",
        domain_state={
            "color": color,
            "point": point,
        },
        actions_allowed=["move"],
    )


def make_intersection_object(point: str) -> Object:
    return Object(
        id=point,
        class_name="intersection",
        class_type="context_fact",
        domain_state={"point": point},
        actions_allowed=[],
    )


def build_objects(
    stones: list[dict[str, Any]],
    intersections: list[str],
) -> dict[str, Object]:
    objects: dict[str, Object] = {}
    for s in stones:
        obj = make_stone_object(
            stone_id=s["id"],
            color=s["color"],
            point=s["point"],
        )
        objects[obj.id] = obj
    for point in intersections:
        obj = make_intersection_object(point)
        objects[obj.id] = obj
    return objects

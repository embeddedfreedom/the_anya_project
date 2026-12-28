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
"""AV object classes (Section 18.4).

Vehicles, pedestrians, and traffic lights are objects with position,
kinematics, and optional signatures.
"""

from typing import Any

from core.book import Concept
from core.object import Object

OBJECT_CLASSES = [
    Concept(
        name="vehicle",
        source="human_taught",
        class_type="object",
        allowed_actions=["move", "rotate", "stop", "mode_switch"],
    ),
    Concept(
        name="pedestrian",
        source="human_taught",
        class_type="object",
        allowed_actions=[],
    ),
    Concept(
        name="traffic_light",
        source="human_taught",
        class_type="context_fact",
        allowed_actions=[],
    ),
]


def make_vehicle_object(
    vehicle_id: str,
    position: list[float],
    velocity: list[float],
    color: str = "unknown",
    speed_limit: float = 30.0,
) -> Object:
    return Object(
        id=vehicle_id,
        class_name="vehicle",
        class_type="object",
        supertype="rigid_body",
        agent_id="agent_" + vehicle_id,
        domain_state={
            "color": color,
            "speed_limit": speed_limit,
            "status": "moving",
        },
        space={"position": tuple(position)},
        kinematics={"velocity": tuple(velocity)},
        material={"rigid": True, "deformable": False},
        affordances=["can_move", "can_collide"],
        actions_allowed=["move", "rotate", "stop", "mode_switch"],
    )


def make_pedestrian_object(
    ped_id: str,
    position: list[float],
) -> Object:
    return Object(
        id=ped_id,
        class_name="pedestrian",
        class_type="object",
        supertype="rigid_body",
        domain_state={},
        space={"position": tuple(position)},
        material={"rigid": True, "deformable": False},
        affordances=["can_move"],
        actions_allowed=[],
    )


def make_traffic_light_object(
    light_id: str,
    position: list[float],
    state: str = "red",
) -> Object:
    return Object(
        id=light_id,
        class_name="traffic_light",
        class_type="context_fact",
        domain_state={"state": state},
        space={"position": tuple(position)},
        actions_allowed=[],
    )


def build_objects(
    vehicles: list[dict[str, Any]],
    pedestrians: list[dict[str, Any]],
    traffic_lights: list[dict[str, Any]],
) -> dict[str, Object]:
    objects: dict[str, Object] = {}
    for v in vehicles:
        obj = make_vehicle_object(
            v["id"],
            v.get("position", [0.0, 0.0]),
            v.get("velocity", [0.0, 0.0]),
            v.get("color", "unknown"),
            v.get("speed_limit", 30.0),
        )
        objects[obj.id] = obj
    for p in pedestrians:
        obj = make_pedestrian_object(
            p["id"],
            p.get("position", [0.0, 0.0]),
        )
        objects[obj.id] = obj
    for t in traffic_lights:
        obj = make_traffic_light_object(
            t["id"],
            t.get("position", [0.0, 0.0]),
            t.get("state", "red"),
        )
        objects[obj.id] = obj
    return objects

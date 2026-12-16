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
) -> Object:
    return Object(
        id=vehicle_id,
        class_name="vehicle",
        class_type="object",
        agent_id="agent_" + vehicle_id,
        domain_state={
            "color": color,
            "speed_limit": 30.0,
        },
        space={"position": tuple(position)},
        kinematics={"velocity": tuple(velocity)},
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
        domain_state={},
        space={"position": tuple(position)},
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
        actions_allowed=[],
    )


def build_objects(
    vehicles: list[dict[str, Any]],
    pedestrians: list[dict[str, Any]],
    traffic_lights: list[dict[str, Any]],
) -> dict[str, Object]:
    objects: dict[str, Object] = {}
    for v in vehicles:
        objects[make_vehicle_object(
            v["id"], v.get("position", [0.0, 0.0]),
            v.get("velocity", [0.0, 0.0]),
            v.get("color", "unknown"),
        ).id] = make_vehicle_object(
            v["id"], v.get("position", [0.0, 0.0]),
            v.get("velocity", [0.0, 0.0]),
            v.get("color", "unknown"),
        )
    for p in pedestrians:
        objects[make_pedestrian_object(
            p["id"], p.get("position", [0.0, 0.0]),
        ).id] = make_pedestrian_object(
            p["id"], p.get("position", [0.0, 0.0]),
        )
    for t in traffic_lights:
        objects[make_traffic_light_object(
            t["id"], t.get("position", [0.0, 0.0]),
            t.get("state", "red"),
        ).id] = make_traffic_light_object(
            t["id"], t.get("position", [0.0, 0.0]),
            t.get("state", "red"),
        )
    return objects

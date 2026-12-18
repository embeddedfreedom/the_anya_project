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
"""AV perception reader (Section 5.1).

Converts structured perception input (bounding boxes, trajectories,
traffic state) into vehicle/pedestrian/traffic_light objects. Signatures
are filled by the core signature extractors (shape/movement/acceleration).
"""

from typing import Any

from core.reader import PerceptionPlugin, PerceptionResult
from domains.av.objects import build_objects

DEFAULT_VEHICLES: list[dict[str, Any]] = []
DEFAULT_PEDESTRIANS: list[dict[str, Any]] = []
DEFAULT_TRAFFIC_LIGHTS: list[dict[str, Any]] = []


class AVReader(PerceptionPlugin):
    name = "av_perception_reader"
    version = "1.0"
    modalities = ["structured", "visual"]
    supported_domains = ["av"]

    def read(self, raw_input: Any, context: dict[str, Any]) -> PerceptionResult:
        vehicles = raw_input.get("vehicles", []) if isinstance(raw_input, dict) else []
        pedestrians = raw_input.get("pedestrians", []) if isinstance(raw_input, dict) else []
        traffic_lights = raw_input.get("traffic_lights", []) if isinstance(raw_input, dict) else []

        if raw_input is None:
            vehicles = DEFAULT_VEHICLES
            pedestrians = DEFAULT_PEDESTRIANS
            traffic_lights = DEFAULT_TRAFFIC_LIGHTS

        try:
            objects = build_objects(vehicles, pedestrians, traffic_lights)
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

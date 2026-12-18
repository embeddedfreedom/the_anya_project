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
"""Block 1: tracking and object permanence (Section 7.2).

Association is greedy nearest assignment; ties break by ``track_id``. Physical
profiles gate on normalized position/velocity; non-physical profiles fall back
to state equality or a registered association function.

A track whose ``missed_frames`` exceeds ``max_missed_frames`` becomes LOST.
Re-acquisition creates a new ``object_id`` whose ``previous_id`` points at the
lost object; the lost track retains its memory links and is not reused.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Callable

from core.copy import WorldState
from core.object import Object

# Universal hardening bounds.
MAX_TRACKS = 100000
MAX_DETECTIONS_PER_UPDATE = 10000


@dataclass
class Track:
    track_id: str
    object_id: str
    agent_id: str | None
    last_state: dict[str, Any]
    last_position: tuple[float, ...] | None = None
    last_velocity: tuple[float, ...] | None = None
    missed_frames: int = 0
    first_seen: float = 0.0
    last_seen: float = 0.0
    lost: bool = False
    replaced_by: str | None = None


def _position_of(obj: Object) -> tuple[float, ...] | None:
    if obj.space and obj.space.get("position") is not None:
        return tuple(float(value) for value in obj.space["position"])
    return None


def _velocity_of(obj: Object) -> tuple[float, ...] | None:
    if obj.kinematics and obj.kinematics.get("velocity") is not None:
        return tuple(float(value) for value in obj.kinematics["velocity"])
    return None


def _distance(a: tuple[float, ...], b: tuple[float, ...]) -> float | None:
    if len(a) != len(b):
        return None
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _signatures_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if set(a) != set(b):
        return False
    for key in a:
        va = a[key]
        vb = b[key]
        if va is None or vb is None:
            return va is vb
        if len(va) != len(vb):
            return False
        for x, y in zip(va, vb):
            if abs(float(x) - float(y)) > 1e-6:
                return False
    return True


class Tracker:
    def __init__(
        self,
        max_missed_frames: int = 5,
        position_gate: float = 1.0,
        velocity_gate: float | None = None,
        association_metric: Callable[[Track, Object], float | None] | None = None,
    ):
        self.max_missed_frames = max_missed_frames
        self.position_gate = position_gate
        self.velocity_gate = velocity_gate
        self.association_metric = association_metric
        self.tracks: dict[str, Track] = {}
        self._objects: dict[str, Object] = {}
        self._object_counter = 0
        self._track_counter = 0
        self._agent_counter = 0

    def _new_object_id(self) -> str:
        self._object_counter += 1
        return f"obj_{self._object_counter:04d}"

    def _new_track_id(self) -> str:
        self._track_counter += 1
        return f"track_{self._track_counter:04d}"

    def _assign_new_agent_id(self, detection: Object) -> str | None:
        if detection.agent_id is not None:
            return detection.agent_id
        if detection.metadata.get("role") == "ego":
            return "ego"
        if detection.class_type == "agent":
            self._agent_counter += 1
            return f"agent_{self._agent_counter}"
        return None

    def _default_cost(self, track: Track, detection: Object) -> float | None:
        position = _position_of(detection)
        if position is not None and track.last_position is not None:
            distance = _distance(position, track.last_position)
            if distance is None or distance > self.position_gate:
                return None
            if self.velocity_gate is not None:
                velocity = _velocity_of(detection)
                if velocity is not None and track.last_velocity is not None:
                    velocity_delta = _distance(velocity, track.last_velocity)
                    if velocity_delta is None or velocity_delta > self.velocity_gate:
                        return None
            return distance
        if track.last_state == detection.domain_state:
            return 0.0
        return None

    def _association_cost(self, track: Track, detection: Object) -> float | None:
        if self.association_metric is not None:
            cost = self.association_metric(track, detection)
            return None if cost is None else float(cost)
        return self._default_cost(track, detection)

    def _reacquire_match(self, lost_track: Track, detection: Object) -> bool:
        lost_object = self._objects.get(lost_track.object_id)
        if lost_object is None:
            return lost_track.last_state == detection.domain_state

        if (
            lost_object.class_name not in ("UNKNOWN", "")
            and detection.class_name not in ("UNKNOWN", "")
            and lost_object.class_name != detection.class_name
        ):
            return False

        if lost_object.signature or detection.signature:
            if not _signatures_equal(lost_object.signature, detection.signature):
                return False

        position = _position_of(detection)
        if position is not None and lost_track.last_position is not None:
            # Physical profiles re-identify by signature + position gate, not
            # by full domain_state equality (position may have changed).
            distance = _distance(position, lost_track.last_position)
            return distance is not None and distance <= self.position_gate

        if lost_object.domain_state != detection.domain_state:
            return False

        if self.velocity_gate is not None:
            velocity = _velocity_of(detection)
            if velocity is not None and lost_track.last_velocity is not None:
                delta = _distance(velocity, lost_track.last_velocity)
                if delta is None or delta > self.velocity_gate:
                    return False
        return True

    def _evict_for_capacity(self) -> None:
        """Make room for one track, evicting lost/oldest tracks first."""
        while len(self.tracks) >= MAX_TRACKS:
            victim = min(
                self.tracks.values(),
                key=lambda t: (
                    0 if t.lost else 1,
                    t.last_seen,
                    t.track_id,
                ),
            )
            del self.tracks[victim.track_id]
            self._objects.pop(victim.object_id, None)

    def _make_track(self, detection: Object, timestamp: float) -> Track:
        self._evict_for_capacity()
        track = Track(
            track_id=self._new_track_id(),
            object_id=detection.id,
            agent_id=detection.agent_id,
            last_state=copy.deepcopy(detection.domain_state),
            last_position=_position_of(detection),
            last_velocity=_velocity_of(detection),
            missed_frames=0,
            first_seen=timestamp,
            last_seen=timestamp,
        )
        self.tracks[track.track_id] = track
        self._objects[detection.id] = copy.deepcopy(detection)
        return track

    def _update_track(self, track: Track, detection: Object, timestamp: float) -> None:
        track.last_state = copy.deepcopy(detection.domain_state)
        track.last_position = _position_of(detection)
        track.last_velocity = _velocity_of(detection)
        track.missed_frames = 0
        track.last_seen = timestamp
        track.lost = False
        if detection.agent_id is not None:
            track.agent_id = detection.agent_id
        self._objects[detection.id] = copy.deepcopy(detection)

    def update(
        self,
        detections: list[Object],
        timestamp: float,
        world: WorldState | None = None,
    ) -> list[Object]:
        """Associate detections with tracks and return the updated objects."""
        # Hardening: cap detections per update.
        if len(detections) > MAX_DETECTIONS_PER_UPDATE:
            detections = detections[:MAX_DETECTIONS_PER_UPDATE]
        detections = list(detections)
        active_tracks = sorted(
            (track for track in self.tracks.values() if not track.lost),
            key=lambda track: track.track_id,
        )

        pairs: list[tuple[float, str, int, Track]] = []
        for track in active_tracks:
            for index, detection in enumerate(detections):
                cost = self._association_cost(track, detection)
                if cost is not None:
                    pairs.append((cost, track.track_id, index, track))
        pairs.sort(key=lambda entry: (entry[0], entry[1], entry[2]))

        matched_track_ids: set[str] = set()
        matched_detections: dict[int, Track] = {}
        for _cost, track_id, index, track in pairs:
            if track_id in matched_track_ids or index in matched_detections:
                continue
            matched_track_ids.add(track_id)
            matched_detections[index] = track

        processed: list[Object | None] = [None] * len(detections)

        for index, track in matched_detections.items():
            detection = detections[index]
            detection.id = track.object_id
            if track.agent_id is not None:
                detection.agent_id = track.agent_id
            old_object = self._objects.get(track.object_id)
            if old_object is not None:
                if detection.previous_id is None:
                    detection.previous_id = old_object.previous_id
                if not detection.memory_links:
                    detection.memory_links = list(old_object.memory_links)
            if world is not None and detection.id in world.objects:
                old_world_object = world.objects[detection.id]
                if not detection.memory_links:
                    detection.memory_links = list(old_world_object.memory_links)
            self._update_track(track, detection, timestamp)
            processed[index] = detection

        lost_tracks = sorted(
            (
                track
                for track in self.tracks.values()
                if track.lost and track.replaced_by is None
            ),
            key=lambda track: track.track_id,
        )
        for index, detection in enumerate(detections):
            if processed[index] is not None:
                continue
            reacquired = next(
                (
                    track
                    for track in lost_tracks
                    if self._reacquire_match(track, detection)
                ),
                None,
            )
            if reacquired is not None:
                lost_tracks = [
                    track for track in lost_tracks if track is not reacquired
                ]
                previous_object = self._objects.get(reacquired.object_id)
                old_world_object = (
                    world.objects.get(reacquired.object_id)
                    if world is not None
                    else None
                )
                detection.id = self._new_object_id()
                detection.previous_id = reacquired.object_id
                if detection.agent_id is None:
                    detection.agent_id = reacquired.agent_id
                if not detection.memory_links:
                    source = old_world_object or previous_object
                    if source is not None:
                        detection.memory_links = list(source.memory_links)
                reacquired.replaced_by = detection.id
            else:
                detection.id = self._new_object_id()
                detection.agent_id = self._assign_new_agent_id(detection)
            self._make_track(detection, timestamp)
            processed[index] = detection

        for track in active_tracks:
            if track.track_id in matched_track_ids:
                continue
            track.missed_frames += 1
            if track.missed_frames > self.max_missed_frames:
                track.lost = True
                if world is not None:
                    old = world.objects.get(track.object_id)
                    if old is not None:
                        old.state = "LOST"

        if world is not None:
            for detection in processed:
                assert detection is not None
                world.objects[detection.id] = detection

        return [detection for detection in processed if detection is not None]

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
"""Phase 1 tracking and object permanence tests (Section 7.2)."""

import unittest

from core.copy import WorldState
from core.object import Object
from core.tracking import Tracker


def make_world() -> WorldState:
    return WorldState(
        world_id="w0",
        step=0,
        time_step=1.0,
        domain="test",
        time_model="discrete",
        mode="normal",
        objects={},
    )


def make_detection(
    raw_id: str,
    position=None,
    state=None,
    class_name="car",
    class_type="object",
    signature=None,
    memory_links=None,
    metadata=None,
    agent_id=None,
    velocity=None,
) -> Object:
    space = {"position": position} if position is not None else None
    kinematics = {"velocity": velocity} if velocity is not None else None
    return Object(
        id=raw_id,
        class_name=class_name,
        class_type=class_type,
        agent_id=agent_id,
        domain_state=dict(state or {}),
        signature=dict(signature or {}),
        signature_valid={name: True for name in (signature or {})},
        space=space,
        kinematics=kinematics,
        memory_links=list(memory_links or []),
        metadata=dict(metadata or {}),
    )


class TrackingTests(unittest.TestCase):
    def test_moving_track_keeps_object_and_track_id(self) -> None:
        tracker = Tracker(position_gate=2.0)
        first = tracker.update([make_detection("raw0", (0.0, 0.0))], 0.0)
        first_id = first[0].id
        first_track = next(iter(tracker.tracks.values()))
        self.assertEqual(first_id, "obj_0001")
        self.assertEqual(first_track.track_id, "track_0001")

        second = tracker.update([make_detection("raw1", (0.5, 0.0))], 1.0)
        self.assertEqual(second[0].id, first_id)
        self.assertEqual(len(tracker.tracks), 1)
        self.assertEqual(second[0].last_accessed, 0.0)
        track = tracker.tracks[first_track.track_id]
        self.assertEqual(track.missed_frames, 0)
        self.assertEqual(track.last_seen, 1.0)
        self.assertEqual(track.last_position, (0.5, 0.0))

    def test_track_ids_are_sequential_and_agent_ids_assigned(self) -> None:
        tracker = Tracker()
        ego = make_detection(
            "raw_ego",
            (0.0, 0.0),
            class_type="agent",
            metadata={"role": "ego"},
        )
        other = make_detection(
            "raw_other",
            (10.0, 0.0),
            class_name="actor",
            class_type="agent",
        )
        output = tracker.update([ego, other], 0.0)
        self.assertEqual([obj.id for obj in output], ["obj_0001", "obj_0002"])
        self.assertEqual([obj.agent_id for obj in output], ["ego", "agent_1"])
        self.assertEqual(
            sorted(track.track_id for track in tracker.tracks.values()),
            ["track_0001", "track_0002"],
        )

        new_agent = tracker.update(
            [
                make_detection(
                    "raw_new",
                    (20.0, 0.0),
                    class_name="actor",
                    class_type="agent",
                )
            ],
            1.0,
        )
        self.assertEqual(new_agent[0].id, "obj_0003")
        self.assertEqual(
            [track.track_id for track in tracker.tracks.values()],
            ["track_0001", "track_0002", "track_0003"],
        )
        self.assertEqual(new_agent[0].agent_id, "agent_2")

    def test_greedy_nearest_with_track_id_tie_break(self) -> None:
        tracker = Tracker(position_gate=2.0)
        initial = tracker.update(
            [
                make_detection("a", (0.0, 0.0)),
                make_detection("b", (2.0, 0.0)),
            ],
            0.0,
        )
        self.assertEqual(initial[0].id, "obj_0001")
        self.assertEqual(initial[1].id, "obj_0002")

        matched = tracker.update([make_detection("c", (1.0, 0.0))], 1.0)
        self.assertEqual(matched[0].id, "obj_0001")

    def test_velocity_gate_rejects_detection(self) -> None:
        tracker = Tracker(position_gate=2.0, velocity_gate=0.5)
        first = tracker.update(
            [make_detection("a", (0.0, 0.0), velocity=(0.0, 0.0))], 0.0
        )
        second = tracker.update(
            [make_detection("b", (0.5, 0.0), velocity=(1.0, 0.0))], 1.0
        )
        self.assertNotEqual(second[0].id, first[0].id)

    def test_lost_track_state_and_reacquire(self) -> None:
        tracker = Tracker(max_missed_frames=2, position_gate=1.0)
        world = make_world()
        signature = {"shape": [0.1, 0.2, 0.3]}
        first = tracker.update(
            [
                make_detection(
                    "raw0",
                    (0.0, 0.0),
                    state={"speed": "slow"},
                    signature=signature,
                    memory_links=["episode_1"],
                )
            ],
            0.0,
            world=world,
        )
        old_id = first[0].id
        self.assertEqual(world.objects[old_id].memory_links, ["episode_1"])

        for tick in range(1, 4):
            tracker.update([], float(tick), world=world)
        self.assertEqual(world.objects[old_id].state, "LOST")
        old_track = next(iter(tracker.tracks.values()))
        self.assertTrue(old_track.lost)

        reappeared = tracker.update(
            [
                make_detection(
                    "raw1",
                    (0.8, 0.0),
                    state={"speed": "fast"},
                    signature=signature,
                )
            ],
            4.0,
            world=world,
        )
        new_object = reappeared[0]
        self.assertNotEqual(new_object.id, old_id)
        self.assertEqual(new_object.previous_id, old_id)
        self.assertEqual(new_object.memory_links, ["episode_1"])
        self.assertEqual(old_track.replaced_by, new_object.id)
        self.assertIn(old_id, world.objects)
        self.assertEqual(world.objects[old_id].state, "LOST")
        self.assertIn(new_object.id, world.objects)

        # Move the live track away so the stale lost track would be the only
        # nearby candidate if it were still active for re-acquisition.
        tracker.update(
            [make_detection("raw_move", (1.8, 0.0), signature=signature)],
            5.0,
        )
        unmatched = tracker.update(
            [make_detection("raw2", (0.2, 0.0), signature=signature)],
            6.0,
        )
        self.assertNotEqual(unmatched[0].id, old_id)
        self.assertNotEqual(unmatched[0].id, new_object.id)
        self.assertIsNone(unmatched[0].previous_id)

    def test_nonphysical_association_uses_domain_state(self) -> None:
        tracker = Tracker()
        first = tracker.update(
            [make_detection("raw0", state={"slot": 1}, class_name="job")],
            0.0,
        )
        same = tracker.update(
            [make_detection("raw1", state={"slot": 1}, class_name="job")],
            1.0,
        )
        self.assertEqual(same[0].id, first[0].id)
        changed = tracker.update(
            [make_detection("raw2", state={"slot": 2}, class_name="job")],
            2.0,
        )
        self.assertNotEqual(changed[0].id, first[0].id)

    def test_custom_association_metric(self) -> None:
        def metric(track, detection):
            if track.last_state.get("group") == detection.domain_state.get("group"):
                return 0.1
            return None

        tracker = Tracker(association_metric=metric)
        first = tracker.update(
            [make_detection("raw0", state={"group": "A", "n": 0})], 0.0
        )
        matched = tracker.update(
            [make_detection("raw1", state={"group": "A", "n": 1})], 1.0
        )
        self.assertEqual(matched[0].id, first[0].id)
        rejected = tracker.update(
            [make_detection("raw2", state={"group": "B", "n": 1})], 2.0
        )
        self.assertNotEqual(rejected[0].id, first[0].id)


if __name__ == "__main__":
    unittest.main()

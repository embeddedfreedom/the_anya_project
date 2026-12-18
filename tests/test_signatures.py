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
"""Phase 1 signature, matching-metric, and hash tests (Section 11)."""

import math
import unittest

from core.copy import WorldState, copy_world
from core.object import Object
from core.profile import DomainProfile
from core.signature import (
    VISUAL_ACCELERATION_LENGTH,
    VISUAL_MOVEMENT_LENGTH,
    VISUAL_SHAPE_LENGTH,
    action_hash,
    build_validity_mask,
    build_visual_signature,
    channel_confidence,
    channel_distance,
    channel_is_valid,
    combined_confidence,
    extract_acceleration_signature,
    extract_movement_signature,
    extract_shape_signature,
    normalize_channel,
    state_hash,
)
from domains.chess import PROFILE, make_world


def transform_polygon(points, angle, scale, dx, dy):
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    transformed = []
    for x, y in points:
        rx = scale * (x * cos_a - y * sin_a) + dx
        ry = scale * (x * sin_a + y * cos_a) + dy
        transformed.append((rx, ry))
    return transformed


def transform_trajectory(trajectory, angle, scale, dx, dy):
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    transformed = []
    for t, x, y in trajectory:
        rx = scale * (x * cos_a - y * sin_a) + dx
        ry = scale * (x * sin_a + y * cos_a) + dy
        transformed.append((t, rx, ry))
    return transformed


class ChannelValidationTests(unittest.TestCase):
    def test_normalize_channel_clips_and_checks_length(self) -> None:
        self.assertEqual(normalize_channel([-0.5, 0.25, 2.0]), [0.0, 0.25, 1.0])
        with self.assertRaises(ValueError):
            normalize_channel([0.1, 0.2], length=3)

    def test_channel_is_valid(self) -> None:
        self.assertTrue(channel_is_valid([0.0, 0.5, 1.0], length=3))
        self.assertFalse(channel_is_valid(None))
        self.assertFalse(channel_is_valid([0.0, 1.5], length=2))
        self.assertFalse(channel_is_valid([0.0, 0.5], length=3))
        self.assertFalse(channel_is_valid([float("nan"), 0.5], length=2))

    def test_build_validity_mask_treats_missing_as_invalid(self) -> None:
        mask = build_validity_mask(
            {"shape": [0.1] * VISUAL_SHAPE_LENGTH, "movement": None},
            {"shape": VISUAL_SHAPE_LENGTH, "movement": VISUAL_MOVEMENT_LENGTH},
        )
        self.assertEqual(mask, {"shape": True, "movement": False})


class DistanceMetricTests(unittest.TestCase):
    def test_weighted_distance_and_valid_components(self) -> None:
        a = [0.0, 0.0]
        b = [1.0, 2.0]
        self.assertAlmostEqual(
            channel_distance(a, b), math.sqrt((1.0 + 4.0) / 2.0)
        )
        self.assertAlmostEqual(
            channel_distance(a, b, weights=[1.0, 3.0]), math.sqrt(13.0 / 4.0)
        )
        self.assertAlmostEqual(
            channel_distance(a, b, valid_components=[True, False]), 1.0
        )
        self.assertIsNone(channel_distance([0.0], [1.0, 2.0]))
        self.assertIsNone(channel_distance(None, b))
        self.assertIsNone(
            channel_distance(a, b, valid_components=[False, False])
        )

    def test_channel_confidence(self) -> None:
        self.assertAlmostEqual(channel_confidence(0.15, 0.3), 0.5)
        self.assertEqual(channel_confidence(1.0, 0.3), 0.0)
        self.assertEqual(channel_confidence(None, 0.3), 0.0)

    def test_combined_confidence_uses_valid_weighted_channels(self) -> None:
        signature = {
            "shape": [0.0, 0.0],
            "movement": [0.0, 0.0],
            "acceleration": None,
        }
        valid = {"shape": True, "movement": True, "acceleration": False}
        templates = {
            "shape": [0.0, 0.0],
            "movement": [0.3, 0.0],
            "acceleration": [0.0, 0.0],
        }
        # shape confidence = 1.0; movement distance = 0.3/sqrt(2) -> confidence
        # = 1 - (0.3/sqrt(2))/0.3 = 1 - 1/sqrt(2).
        score = combined_confidence(
            signature,
            valid,
            templates,
            signature_weights={"shape": 1.0, "movement": 3.0},
            threshold=0.3,
        )
        expected = (1.0 + 3.0 * (1.0 - 1.0 / math.sqrt(2.0))) / 4.0
        self.assertAlmostEqual(score, expected)
        self.assertEqual(
            combined_confidence({}, {}, templates), 0.0
        )


class VisualShapeTests(unittest.TestCase):
    def test_shape_channel_length_bounds_and_invariance(self) -> None:
        square = [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (0.0, 2.0)]
        base = extract_shape_signature(square)
        self.assertIsNotNone(base)
        self.assertEqual(len(base), VISUAL_SHAPE_LENGTH)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in base))

        transformed = transform_polygon(square, 0.7, 3.2, 17.0, -5.0)
        rotated = extract_shape_signature(transformed)
        self.assertIsNotNone(rotated)
        max_diff = max(abs(a - b) for a, b in zip(base, rotated))
        self.assertLess(max_diff, 1e-6)

    def test_shape_channel_rejects_degenerate_contours(self) -> None:
        self.assertIsNone(extract_shape_signature([(0, 0), (1, 1)]))
        self.assertIsNone(
            extract_shape_signature([(0, 0), (1, 1), (2, 2), (3, 3)])
        )


class VisualTrajectoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.trajectory = [
            (index * 0.1, 0.05 * index * index, 0.002 * index**3)
            for index in range(20)
        ]

    def test_movement_and_acceleration_lengths_and_invariance(self) -> None:
        movement = extract_movement_signature(self.trajectory)
        acceleration = extract_acceleration_signature(self.trajectory)
        self.assertEqual(len(movement), VISUAL_MOVEMENT_LENGTH)
        self.assertEqual(len(acceleration), VISUAL_ACCELERATION_LENGTH)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in movement))
        self.assertTrue(all(0.0 <= value <= 1.0 for value in acceleration))
        self.assertAlmostEqual(sum(acceleration[-4:]), 1.0)

        transformed = transform_trajectory(
            self.trajectory, 1.1, 2.5, 4.0, -2.0
        )
        movement_2 = extract_movement_signature(transformed)
        acceleration_2 = extract_acceleration_signature(transformed)
        self.assertLess(
            max(abs(a - b) for a, b in zip(movement, movement_2)), 1e-6
        )
        self.assertLess(
            max(abs(a - b) for a, b in zip(acceleration, acceleration_2)),
            1e-6,
        )

    def test_short_or_malformed_trajectory_is_invalid(self) -> None:
        self.assertIsNone(
            extract_movement_signature([(0, 0, 0), (1, 1, 1)])
        )
        self.assertIsNone(
            extract_acceleration_signature([(0, 0, 0), (1, 1, 1)])
        )
        bad_time = [(0, 0, 0), (1, 1, 0), (1, 2, 0)] + [
            (index, index, 0) for index in range(3, 9)
        ]
        self.assertIsNone(extract_movement_signature(bad_time))

    def test_stationary_object_has_valid_zero_movement(self) -> None:
        stationary = [(index * 0.1, 2.0, 3.0) for index in range(10)]
        movement = extract_movement_signature(stationary)
        acceleration = extract_acceleration_signature(stationary)
        self.assertEqual(movement, [0.0] * VISUAL_MOVEMENT_LENGTH)
        self.assertEqual(acceleration, [0.0] * 16 + [1.0, 0.0, 0.0, 0.0])
        self.assertNotEqual(movement, None)
        self.assertNotEqual(acceleration, None)

    def test_build_visual_signature_validity_mask(self) -> None:
        square = [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (0.0, 2.0)]
        signature, valid = build_visual_signature(square, self.trajectory)
        self.assertTrue(all(valid.values()))
        self.assertEqual(len(signature["shape"]), VISUAL_SHAPE_LENGTH)

        signature_2, valid_2 = build_visual_signature(contour=None)
        self.assertIsNone(signature_2["shape"])
        self.assertFalse(valid_2["shape"])
        self.assertFalse(valid_2["movement"])


class HashTests(unittest.TestCase):
    def test_state_hash_is_deterministic_and_order_independent(self) -> None:
        world = make_world()
        first = state_hash(world, PROFILE)
        self.assertEqual(len(first), 16)
        self.assertEqual(first, state_hash(world, PROFILE))

        reordered = copy_world(world)
        reordered.objects = dict(
            reversed(list(reordered.objects.items()))
        )
        self.assertEqual(first, state_hash(reordered, PROFILE))

    def test_state_hash_excludes_volatile_fields(self) -> None:
        world = make_world()
        before = state_hash(world, PROFILE)
        changed = copy_world(world)
        changed.objects["white_P_e2"].salience = 0.9
        changed.objects["white_P_e2"].recognition_confidence = 0.2
        changed.objects["white_P_e2"].memory_links.append("episode_1")
        changed.objects["white_P_e2"].relations["same_agent"] = ["white_P_d2"]
        changed.objects["white_P_e2"].intentions.append({"goal_hint": "x"})
        changed.last_accessed = 99.0
        self.assertEqual(before, state_hash(changed, PROFILE))

    def test_state_hash_changes_with_meaningful_state(self) -> None:
        world = make_world()
        before = state_hash(world, PROFILE)
        changed = copy_world(world)
        changed.objects["white_P_e2"].domain_state["square"] = "e4"
        self.assertNotEqual(before, state_hash(changed, PROFILE))

        changed_mode = copy_world(world)
        changed_mode.mode = "test_mode"
        self.assertNotEqual(before, state_hash(changed_mode, PROFILE))

    def test_profile_canonicalizer_filters_state(self) -> None:
        profile = DomainProfile(
            name="test",
            state_schema={"fields": ["value"]},
            state_space="symbolic",
            time_kind="discrete",
        )
        world = WorldState(
            world_id="w0",
            step=0,
            time_step=1.0,
            domain="test",
            time_model="discrete",
            mode="normal",
            objects={
                "a": Object(
                    id="a",
                    class_name="token",
                    domain_state={"value": 1, "volatile": "x"},
                )
            },
        )
        before = state_hash(world, profile)
        world.objects["a"].domain_state["volatile"] = "y"
        self.assertEqual(before, state_hash(world, profile))

    def test_action_hash_deterministic(self) -> None:
        first = action_hash("move", {"job": "job_A", "start": 7}, "ego")
        second = action_hash("move", {"start": 7, "job": "job_A"}, "ego")
        third = action_hash("move", {"job": "job_A", "start": 8}, "ego")
        self.assertEqual(first, second)
        self.assertNotEqual(first, third)
        self.assertEqual(len(first), 16)


if __name__ == "__main__":
    unittest.main()

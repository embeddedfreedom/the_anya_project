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
"""Phase 1 DomainProfile contract tests (Sections 4.1, 10, 18.6)."""

import unittest

from core.profile import (
    CANONICAL_PRIMITIVES,
    ActionSchema,
    DomainProfile,
    SignatureChannel,
    canonicalize_value,
    validate_action_schema,
)
from domains.scheduling import PROFILE


class DomainProfileTests(unittest.TestCase):
    def test_canonical_primitives(self) -> None:
        self.assertEqual(
            CANONICAL_PRIMITIVES,
            {
                "move",
                "rotate",
                "scale",
                "stop",
                "attach",
                "detach",
                "insert",
                "mode_switch",
            },
        )

    def test_signature_channel_validates(self) -> None:
        channel = SignatureChannel(name="shape", length=41, weight=0.5)
        self.assertEqual(channel.length, 41)
        with self.assertRaises(ValueError):
            SignatureChannel(name="", length=1)
        with self.assertRaises(ValueError):
            SignatureChannel(name="shape", length=0)
        with self.assertRaises(ValueError):
            SignatureChannel(name="shape", length=1, weight=-1.0)

    def test_action_schema_validation(self) -> None:
        schema = ActionSchema(name="move_job", primitive="move")
        validate_action_schema(schema)
        validate_action_schema(schema, {"move", "stop"})
        with self.assertRaises(ValueError):
            validate_action_schema(schema, {"stop"})
        with self.assertRaises(ValueError):
            validate_action_schema(ActionSchema(name="bad", primitive="teleport"))
        validate_action_schema(
            ActionSchema(name="custom_action", primitive="custom:paint")
        )

    def test_canonicalize_value_is_deterministic(self) -> None:
        left = {"b": {3, 1, 2}, "a": (1, 2), "c": -0.0}
        right = {"c": 0.0, "a": [1, 2], "b": {1, 2, 3}}
        self.assertEqual(canonicalize_value(left), canonicalize_value(right))

    def test_scheduling_profile_implements_contract(self) -> None:
        self.assertIsInstance(PROFILE, DomainProfile)
        self.assertEqual(PROFILE.name, "scheduling")
        self.assertEqual(PROFILE.state_space, "schedule")
        self.assertEqual(PROFILE.time_kind, "event")
        self.assertEqual(PROFILE.fail_safe, "freeze_schedule")
        self.assertEqual(set(PROFILE.modes), {"normal", "recovery"})
        self.assertEqual(
            [schema.primitive for schema in PROFILE.action_schemas],
            ["move", "stop"],
        )
        self.assertEqual(
            PROFILE.configuration.get("unknown_policy"), "cautious"
        )
        for schema in PROFILE.action_schemas:
            validate_action_schema(schema, {"move", "stop"})


if __name__ == "__main__":
    unittest.main()

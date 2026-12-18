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
"""Block 3 Thought Copy and conflict resolver tests (Sections 7.1 and 7.4)."""

import unittest

from core.copy import (
    ConflictResolver,
    WorldState,
    copy_world,
    same_agent_two_actions,
)
from core.object import Object


class ThoughtCopyTests(unittest.TestCase):
    def test_copy_has_new_identity_and_parent(self) -> None:
        from core.copy import copy_world as cw

        world = WorldState(
            world_id="world_0",
            step=0,
            time_step=1.0,
            timestamp=0.0,
            domain="test",
            time_model="discrete",
            mode="normal",
            objects={},
        )
        copied = cw(world)
        self.assertNotEqual(copied.world_id, world.world_id)
        self.assertEqual(copied.parent_world_id, world.world_id)

    def test_mutating_copy_does_not_affect_original(self) -> None:
        obj = Object(
            id="job_A",
            class_name="job",
            domain_state={"start": 7, "resource": "R1"},
        )
        world = WorldState(
            world_id="world_0",
            step=0,
            time_step=1.0,
            timestamp=0.0,
            domain="chess",
            time_model="discrete",
            mode="normal",
            objects={"job_A": obj},
        )
        copied = copy_world(world)
        copied.objects["job_A"].domain_state["start"] = 99
        self.assertEqual(world.objects["job_A"].domain_state["start"], 7)

    def test_copy_is_independent(self) -> None:
        obj = Object(
            id="job_A",
            class_name="job",
            domain_state={"start": 7},
        )
        world = WorldState(
            world_id="w0",
            step=0,
            time_step=1.0,
            timestamp=0.0,
            domain="test",
            time_model="discrete",
            mode="normal",
            objects={"job_A": obj},
        )
        copied = copy_world(world, new_world_id="copy_42")
        self.assertEqual(copied.world_id, "copy_42")
        self.assertEqual(copied.parent_world_id, "w0")
        # New objects dict, same contents.
        self.assertIsNot(world.objects, copied.objects)


if __name__ == "__main__":
    unittest.main()

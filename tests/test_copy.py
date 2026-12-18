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
from domains.scheduling.conflict_rules import (
    double_booked_resource,
    missed_deadline,
)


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
            domain="scheduling",
            time_model="event",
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


class ConflictResolverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.resolver = ConflictResolver()
        self.resolver.register_rule(
            "double_booked_resource", double_booked_resource
        )
        self.resolver.register_rule("missed_deadline", missed_deadline)

    def _make_world(self) -> WorldState:
        return WorldState(
            world_id="w0",
            step=0,
            time_step=1.0,
            timestamp=0.0,
            domain="scheduling",
            time_model="event",
            mode="normal",
            objects={
                "job_A": Object(
                    id="job_A",
                    class_name="job",
                    agent_id="ego",
                    domain_state={
                        "resource": "R1",
                        "start": 2,
                        "duration": 3,
                        "deadline": 9,
                    },
                ),
                "job_B": Object(
                    id="job_B",
                    class_name="job",
                    domain_state={
                        "resource": "R1",
                        "start": 5,
                        "duration": 3,
                        "deadline": 12,
                    },
                ),
            },
        )

    def test_no_conflict_feasible(self) -> None:
        world = self._make_world()
        candidate = {
            "action": "move",
            "job_id": "job_A",
            "resource": "R2",
            "start": 0,
            "duration": 4,
        }
        result = self.resolver.resolve(world, candidate, agent_id="ego")
        self.assertTrue(result.feasible)
        self.assertEqual(len(result.conflicts), 0)

    def test_double_booked_resource_is_hard(self) -> None:
        world = self._make_world()
        # job_A on R1 t=2..5 overlaps job_B on R1 t=5..8? No, 2..5 vs 5..8, start < end (2<8) and 5<5? No, 5<5 is false.
        # Try t=4: job_A 4..7 overlaps job_B 5..8.
        candidate = {
            "action": "move",
            "job_id": "job_A",
            "resource": "R1",
            "start": 4,
            "duration": 3,
        }
        result = self.resolver.resolve(world, candidate, agent_id="ego")
        self.assertFalse(result.feasible)
        self.assertEqual(len(result.conflicts), 1)
        self.assertEqual(result.conflicts[0].rule, "double_booked_resource")
        self.assertEqual(result.conflicts[0].severity, "hard")

    def test_missed_deadline_is_hard(self) -> None:
        world = self._make_world()
        # job_A deadline 9, move to R2 start 6 duration 4 -> finish 10 > 9
        # (R2 has no other bookings, so only deadline conflicts)
        candidate = {
            "action": "move",
            "job_id": "job_A",
            "resource": "R2",
            "start": 6,
            "duration": 4,
        }
        result = self.resolver.resolve(world, candidate, agent_id="ego")
        self.assertFalse(result.feasible)
        self.assertEqual(len(result.conflicts), 1)
        self.assertEqual(result.conflicts[0].rule, "missed_deadline")
        self.assertEqual(result.conflicts[0].severity, "hard")

    def test_no_conflict_feasible_with_agent(self) -> None:
        world = self._make_world()
        candidate = {
            "action": "move",
            "job_id": "job_A",
            "resource": "R2",
            "start": 0,
            "duration": 4,
        }
        result = self.resolver.resolve(world, candidate, agent_id="ego")
        self.assertTrue(result.feasible)
        self.assertEqual(len(result.conflicts), 0)

    def test_multiple_conflicts(self) -> None:
        world = self._make_world()
        candidate = {
            "action": "move",
            "job_id": "job_A",
            "resource": "R1",
            "start": 6,
            "duration": 4,
        }
        result = self.resolver.resolve(world, candidate, agent_id="ego")
        self.assertFalse(result.feasible)
        rules = {c.rule for c in result.conflicts}
        self.assertIn("double_booked_resource", rules)
        self.assertIn("missed_deadline", rules)

    def test_conflict_trace_contains_values(self) -> None:
        world = self._make_world()
        candidate = {
            "action": "move",
            "job_id": "job_A",
            "resource": "R1",
            "start": 4,
            "duration": 3,
        }
        result = self.resolver.resolve(world, candidate, agent_id="ego")
        conflict = result.conflicts[0]
        self.assertIn("resource", conflict.values)
        self.assertEqual(conflict.values["resource"], "R1")


if __name__ == "__main__":
    unittest.main()

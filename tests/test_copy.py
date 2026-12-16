"""Thought Copy independence tests (Section 7.1)."""

import unittest

from core.copy import copy_world
from domains.scheduling.config import make_world


class ThoughtCopyTests(unittest.TestCase):
    def test_copy_has_new_identity_and_parent(self) -> None:
        world = make_world()
        copied = copy_world(world)
        self.assertNotEqual(copied.world_id, world.world_id)
        self.assertEqual(copied.parent_world_id, world.world_id)

    def test_mutating_copy_does_not_affect_original(self) -> None:
        world = make_world()
        copied = copy_world(world)
        copied.objects["job_A"].domain_state["start"] = 99
        copied.objects["job_A"].domain_state["resource"] = "R2"
        self.assertEqual(world.objects["job_A"].domain_state["start"], 7)
        self.assertEqual(world.objects["job_A"].domain_state["resource"], "R1")


if __name__ == "__main__":
    unittest.main()

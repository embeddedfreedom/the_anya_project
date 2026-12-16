"""Thought Engine sanity tests (Blocks 3-4 slice)."""

import unittest

from core.engine import decide, fingerprint
from domains.scheduling import PROFILE, make_world


class EngineTests(unittest.TestCase):
    def test_scenario_1_selects_recovery_reassignment(self) -> None:
        world = make_world()
        before = fingerprint(world)
        trace = decide(world, PROFILE, trace_id="t1")

        self.assertEqual(trace["selected"]["action_id"], "move(job_A -> R2 @ t=7)")
        self.assertTrue(trace["selected"]["feasible"])
        self.assertEqual(trace["final_mode"], "recovery")
        self.assertEqual(trace["abandoned"], "recovery")
        self.assertTrue(trace["original_untouched"])
        self.assertEqual(fingerprint(world), before)
        self.assertEqual(trace["modes_tried"][0]["mode"], "normal")
        self.assertTrue(
            all(not c["feasible"] for c in trace["modes_tried"][0]["candidates"])
        )

    def test_scenario_2_fails_safe_without_mutation(self) -> None:
        world = make_world({"R1": 7, "R2": 7})
        before = fingerprint(world)
        trace = decide(world, PROFILE, trace_id="t2")

        self.assertNotIn("selected", trace)
        self.assertIn("fail_safe", trace)
        self.assertTrue(trace["fail_safe"]["invoked"])
        self.assertTrue(trace["original_untouched"])
        self.assertEqual(fingerprint(world), before)
        self.assertEqual(len(trace["modes_tried"]), 2)

    def test_deterministic(self) -> None:
        first = decide(make_world(), PROFILE, trace_id="t")
        second = decide(make_world(), PROFILE, trace_id="t")
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()

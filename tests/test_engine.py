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
"""Thought Engine tests for the generic core engine (Sections 8 and 18.6)."""

import unittest

from core.engine import EngineConfig, ThoughtEngine
from core.memory import MemorySystem
from core.signature import state_hash
from domains.scheduling import PROFILE, make_world


class GenericEngineSchedulingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.memory = MemorySystem()
        self.engine = ThoughtEngine(
            PROFILE,
            self.memory,
            EngineConfig(horizon=2, max_projections=100),
        )

    def test_scenario_1_selects_recovery_reassignment(self) -> None:
        world = make_world()
        before = state_hash(world, PROFILE)
        trace = self.engine.decide(world, PROFILE, trace_id="t1")

        self.assertEqual(trace["selected"], "move(job_A -> R2 @ t=7)")
        self.assertEqual(trace["final_mode"], "recovery")
        self.assertEqual(trace["mode"], "normal")
        self.assertEqual(trace["abandoned_modes"], ["normal"])
        self.assertEqual(len(trace["mode_switches"]), 1)
        self.assertEqual(trace["mode_switches"][0]["from"], "normal")
        self.assertEqual(trace["mode_switches"][0]["to"], "recovery")
        self.assertEqual(state_hash(world, PROFILE), before)

        attempts = trace["mode_attempts"]
        self.assertEqual([a["mode"] for a in attempts], ["normal", "recovery"])
        self.assertTrue(
            all(not c["feasible"] for c in attempts[0]["candidates"])
        )
        feasible = [c for c in attempts[1]["candidates"] if c["feasible"]]
        self.assertTrue(feasible)
        self.assertEqual(feasible[0]["action_id"], trace["selected"])

        # Episode is created for the decision.
        self.assertEqual(len(self.memory.episodes), 1)
        episode = self.memory.episodes[0]
        self.assertEqual(episode.outcome, "success")
        self.assertEqual(episode.decision_trace_id, "t1")
        self.assertEqual(episode.world_state_before_hash, before)

    def test_decision_trace_and_candidate_fields(self) -> None:
        world = make_world()
        trace = self.engine.decide(world, PROFILE, trace_id="t_fields")
        required = [
            "trace_id",
            "timestamp",
            "domain",
            "snapshot_id",
            "world_state_hash",
            "mode",
            "goal_summary",
            "working_memory",
            "activation_chain",
            "candidates",
            "selected",
            "selection_key",
            "reason",
            "context_injections",
            "constraints_overridden",
            "mode_switches",
            "unknown_objects",
            "unknown_policy_applied",
            "budget",
            "fail_safe",
            "weights",
            "plugin_versions",
        ]
        for name in required:
            self.assertIn(name, trace)
        self.assertTrue(trace["candidates"])
        candidate = trace["candidates"][0]
        for name in (
            "action_id",
            "schema",
            "parameters",
            "agent_id",
            "feasible",
            "rejection_reason",
            "collision_events",
            "constraints",
            "total_violation",
            "raw_violation",
            "cost",
            "cost_breakdown",
            "recognition_confidence",
            "feasibility_confidence",
            "projection_confidence",
            "projection",
            "memories_consulted",
            "unknown_objects",
        ):
            self.assertIn(name, candidate)
        self.assertIn("elapsed_ms", trace["budget"])
        self.assertIn("projections", trace["budget"])

    def test_scenario_2_fails_safe_without_mutation(self) -> None:
        world = make_world({"R1": 7, "R2": 7})
        before = state_hash(world, PROFILE)
        trace = self.engine.decide(world, PROFILE, trace_id="t2")

        self.assertIsNone(trace["selected"])
        self.assertEqual(trace["final_mode"], "normal")
        self.assertTrue(trace["fail_safe"]["invoked"])
        self.assertEqual(trace["fail_safe"]["hook"], "freeze_schedule")
        self.assertEqual(trace["fail_safe"]["result"], "schedule_frozen")
        self.assertEqual(state_hash(world, PROFILE), before)
        self.assertEqual(
            [a["mode"] for a in trace["mode_attempts"]], ["normal", "recovery"]
        )
        self.assertEqual(len(self.memory.episodes), 1)
        self.assertEqual(self.memory.episodes[0].outcome, "fail_safe")

    def test_budget_exhaustion_invokes_fail_safe(self) -> None:
        engine = ThoughtEngine(
            PROFILE, MemorySystem(), EngineConfig(horizon=2, max_projections=1)
        )
        world = make_world()
        before = state_hash(world, PROFILE)
        trace = engine.decide(world, PROFILE, trace_id="t_budget")
        self.assertTrue(trace["budget_exhausted"])
        self.assertTrue(trace["budget"]["exhausted"])
        self.assertIsNone(trace["selected"])
        self.assertTrue(trace["fail_safe"]["invoked"])
        self.assertEqual(state_hash(world, PROFILE), before)

    def test_context_fact_is_traced_on_thought_copy(self) -> None:
        world = make_world()
        fact = {
            "id": "fact_1",
            "object_ids": ["job_A"],
            "resource_availability": {"R1": 7, "R2": 7},
        }
        trace = self.engine.decide(
            world, PROFILE, trace_id="t_ctx", context_facts=[fact]
        )
        self.assertIn("fact_1", trace["context_injections"])
        self.assertTrue(trace["context_injection_details"])
        self.assertTrue(
            any(
                c.get("context_changed")
                for attempt in trace["mode_attempts"]
                for c in attempt["candidates"]
            )
        )

    def test_deterministic(self) -> None:
        first = ThoughtEngine(
            PROFILE, MemorySystem(), EngineConfig(horizon=2, max_projections=100)
        ).decide(make_world(), PROFILE, trace_id="t")
        second = ThoughtEngine(
            PROFILE, MemorySystem(), EngineConfig(horizon=2, max_projections=100)
        ).decide(make_world(), PROFILE, trace_id="t")
        self.assertEqual(first["selected"], second["selected"])
        self.assertEqual(first["final_mode"], second["final_mode"])
        self.assertEqual(first["reason"], second["reason"])
        self.assertEqual(
            [a["mode"] for a in first["mode_attempts"]],
            [a["mode"] for a in second["mode_attempts"]],
        )


if __name__ == "__main__":
    unittest.main()

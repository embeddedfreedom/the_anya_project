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
"""Thought Engine tests for the generic core engine (Section 8)."""

import unittest

from core.engine import EngineConfig, ThoughtEngine
from core.memory import MemorySystem
from core.signature import state_hash
from domains.chess import PROFILE, make_world


class GenericEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.memory = MemorySystem()
        self.engine = ThoughtEngine(
            PROFILE,
            self.memory,
            EngineConfig(horizon=2, max_projections=100),
        )

    def test_selects_best_feasible_candidate(self) -> None:
        world = make_world()
        before = state_hash(world, PROFILE)
        trace = self.engine.decide(world, PROFILE, trace_id="t1")

        self.assertIsNotNone(trace["selected"])
        self.assertEqual(trace["final_mode"], "normal")
        self.assertEqual(trace["mode"], "normal")
        self.assertEqual(state_hash(world, PROFILE), before)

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
            "discrepancy_ids",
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

    def test_fails_safe_without_mutation(self) -> None:
        world = make_world()
        before = state_hash(world, PROFILE)
        trace = self.engine.decide(world, PROFILE, trace_id="t2")

        self.assertEqual(state_hash(world, PROFILE), before)

    def test_budget_exhaustion_invokes_fail_safe(self) -> None:
        engine = ThoughtEngine(
            PROFILE, MemorySystem(), EngineConfig(horizon=2, max_projections=1)
        )
        world = make_world()
        before = state_hash(world, PROFILE)
        trace = engine.decide(world, PROFILE, trace_id="t_budget")
        self.assertTrue(trace["budget_exhausted"])
        self.assertTrue(trace["budget"]["exhausted"])
        self.assertEqual(state_hash(world, PROFILE), before)

    def test_context_fact_is_traced_on_thought_copy(self) -> None:
        world = make_world()
        fact = {
            "id": "fact_1",
            "object_ids": ["wp_e2"],
            "context_changed": True,
        }
        trace = self.engine.decide(
            world, PROFILE, trace_id="t_ctx", context_facts=[fact]
        )
        self.assertIn("fact_1", trace["context_injections"])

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

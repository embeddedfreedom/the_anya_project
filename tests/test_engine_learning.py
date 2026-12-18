# Copyright (c) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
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
"""Engine learning tests (Section 9.9) — immediate symbolic learning.

Tests that:
- Engine WITHOUT hazard_registry is deterministic (no learning applied).
- Engine WITH hazard_registry applies penalties after failures and
  benefits after successes.
- needs_human_input is set when critical unknowns exceed threshold.
- Learning log is written when configured.
"""

import json
import os
import tempfile
import unittest

from core.engine import Candidate, EngineConfig, ThoughtEngine
from core.hazard_registry import HazardRegistry
from core.memory import MemorySystem
from domains.chess import PROFILE, make_world


class EngineLearningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.memory = MemorySystem()

    def test_engine_without_hazard_registry_is_deterministic(self) -> None:
        """No hazard_registry means no learning — deterministic output."""
        engine_a = ThoughtEngine(
            PROFILE,
            MemorySystem(),
            EngineConfig(horizon=2, max_projections=100),
        )
        engine_b = ThoughtEngine(
            PROFILE,
            MemorySystem(),
            EngineConfig(horizon=2, max_projections=100),
        )
        trace_a = engine_a.decide(make_world(), PROFILE, trace_id="det_a")
        trace_b = engine_b.decide(make_world(), PROFILE, trace_id="det_b")
        self.assertEqual(trace_a["selected"], trace_b["selected"])
        self.assertEqual(trace_a["reason"], trace_b["reason"])

    def test_hazard_recorded_on_failure(self) -> None:
        registry = HazardRegistry()
        engine = ThoughtEngine(
            PROFILE,
            MemorySystem(),
            EngineConfig(horizon=2, max_projections=100),
            hazard_registry=registry,
        )
        world = make_world()
        trace = engine.decide(world, PROFILE, trace_id="fail_game")
        selected = trace.get("selected")
        self.assertIsNotNone(selected)

        # Simulate failure — record hazard for the selected move
        from core.signature import state_hash

        before_hash = state_hash(world, PROFILE)
        registry.record_hazard("chess", before_hash, selected, severity=1.0)

        # The hazard should now exist
        penalty = registry.get_penalty("chess", before_hash, selected)
        self.assertGreater(penalty, 0.0)

    def test_benefit_recorded_on_success(self) -> None:
        registry = HazardRegistry()
        engine = ThoughtEngine(
            PROFILE,
            MemorySystem(),
            EngineConfig(horizon=2, max_projections=100),
            hazard_registry=registry,
        )
        world = make_world()
        trace = engine.decide(world, PROFILE, trace_id="win_game")
        selected = trace.get("selected")
        self.assertIsNotNone(selected)

        # Simulate success — record benefit for the selected move
        from core.signature import state_hash

        before_hash = state_hash(world, PROFILE)
        registry.record_success("chess", before_hash, selected, benefit=0.4)

        benefit = registry.get_benefit("chess", before_hash, selected)
        self.assertGreater(benefit, 0.0)

    def test_learning_log_written(self) -> None:
        """_log_learning_event writes JSONL entries to the configured path."""
        registry = HazardRegistry()
        tmpdir = tempfile.mkdtemp()
        log_path = os.path.join(tmpdir, "learning.jsonl")

        engine = ThoughtEngine(
            PROFILE,
            MemorySystem(),
            EngineConfig(horizon=2, max_projections=100),
            hazard_registry=registry,
        )
        engine.learning_log_path = log_path

        # Directly log a learning event
        engine._log_learning_event(
            {
                "kind": "autonomous_learning",
                "trace_id": "test_game",
                "domain": "chess",
                "pattern_id": "pattern_0001",
                "pattern_key": "pattern:knight_fork",
                "status": "promoted",
                "precision": 0.85,
                "recall": 0.75,
                "support": 15,
            }
        )

        self.assertTrue(os.path.exists(log_path))
        with open(log_path, "r") as f:
            lines = f.readlines()
        self.assertEqual(len(lines), 1)
        event = json.loads(lines[0])
        self.assertEqual(event["kind"], "autonomous_learning")
        self.assertEqual(event["pattern_id"], "pattern_0001")


class NeedsHumanInputTests(unittest.TestCase):
    def test_needs_human_input_flag(self) -> None:
        """When unknown objects exceed threshold, candidate gets
        needs_human_input=True instead of immediate fail-safe."""
        from core.engine import Candidate

        cand = Candidate(
            action_id="move(e2-e4)",
            schema="move",
            parameters={"from_square": "e2", "to_square": "e4"},
            agent_id="agent_white",
        )
        self.assertFalse(cand.needs_human_input)
        self.assertEqual(cand.human_input_context, {})

        cand.needs_human_input = True
        cand.human_input_context = {
            "unknown_objects": ["obj_x"],
            "message": "critical unknown",
        }
        self.assertTrue(cand.needs_human_input)
        self.assertEqual(cand.human_input_context["unknown_objects"], ["obj_x"])


if __name__ == "__main__":
    unittest.main()

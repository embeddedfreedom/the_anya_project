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
"""AV domain spatial-projection tests (Section 18.4).

Verifies that the reference AV profile projects moving agents and evaluates
collision, traffic-light, speed-limit, and goal-distance constraints on the
projected positions rather than on the static initial snapshot.
"""

import unittest

from core.engine import EngineConfig, ThoughtEngine
from core.memory import MemorySystem
from domains.av import PROFILE, make_world


class AVDomainSpatialTests(unittest.TestCase):
    """End-to-end spatial projection checks for the AV profile."""

    def setUp(self) -> None:
        self.memory = MemorySystem()
        self.engine = ThoughtEngine(
            PROFILE,
            self.memory,
            EngineConfig(horizon=2, max_projections=200),
        )

    def _candidates(self, trace: dict) -> dict:
        return {
            candidate["action_id"]: candidate
            for candidate in trace["candidates"]
        }

    def test_default_scene_projects_lead_and_selects_stop(self) -> None:
        """The hazard scene projects the moving lead and rejects proceeding."""
        world = make_world()
        original_ego = tuple(world.objects["ego"].space["position"])
        original_lead = tuple(world.objects["lead"].space["position"])

        trace = self.engine.decide(world, PROFILE, trace_id="av_hazard")

        # The real world is untouched by Thought Copy projection.
        self.assertEqual(tuple(world.objects["ego"].space["position"]), original_ego)
        self.assertEqual(tuple(world.objects["lead"].space["position"]), original_lead)

        self.assertEqual(trace["selected"], "stop(ego)")
        self.assertEqual(trace["final_mode"], "normal")
        self.assertEqual(trace["budget"]["projections"], 5)

        candidates = self._candidates(trace)
        continue_cand = candidates["continue(ego)"]
        self.assertFalse(continue_cand["feasible"])
        self.assertIn(
            "collision with lead at distance 1.90m",
            continue_cand["rejection_reason"],
        )
        self.assertIn(
            "red traffic light tl_1 at distance 3.70m",
            continue_cand["rejection_reason"],
        )

        # Projection really contains the predicted second agent step.
        self.assertEqual(len(continue_cand["projection"]), 2)
        predicted = continue_cand["projection"][1]["agent_predictions"]
        self.assertIn("agent_lead", predicted)
        self.assertEqual(predicted["agent_lead"]["action_id"], "continue(lead)")

        stop_cand = candidates["stop(ego)"]
        self.assertTrue(stop_cand["feasible"])
        self.assertLess(
            stop_cand["cost"], candidates["rotate_left(ego)"]["cost"]
        )

    def test_clear_road_continue_selected_by_goal_progress(self) -> None:
        """With no hazard, moving toward the destination beats stopping."""
        world = make_world(
            vehicles=[
                {"id": "ego", "role": "ego", "position": [0.0, 0.0],
                 "velocity": [8.0, 0.0], "speed_limit": 30.0},
            ],
            pedestrians=[],
            traffic_lights=[],
            destination=[20.0, 0.0],
        )

        trace = self.engine.decide(world, PROFILE, trace_id="av_clear")

        candidates = self._candidates(trace)
        self.assertEqual(trace["selected"], "continue(ego)")
        self.assertTrue(candidates["continue(ego)"]["feasible"])
        self.assertLess(
            candidates["continue(ego)"]["cost"],
            candidates["stop(ego)"]["cost"],
        )
        self.assertLess(
            candidates["continue(ego)"]["cost_breakdown"]["goal_distance"],
            candidates["stop(ego)"]["cost_breakdown"]["goal_distance"],
        )

    def test_red_light_rejects_proceeding_but_allows_stop(self) -> None:
        """Stopping inside the red-light zone is allowed; driving on is not."""
        world = make_world(
            vehicles=[
                {"id": "ego", "role": "ego", "position": [0.0, 0.0],
                 "velocity": [8.0, 0.0], "speed_limit": 30.0},
            ],
            pedestrians=[],
            traffic_lights=[
                {"id": "tl_1", "position": [4.0, 0.0], "state": "red"},
            ],
        )

        trace = self.engine.decide(world, PROFILE, trace_id="av_red_light")
        candidates = self._candidates(trace)

        self.assertEqual(trace["selected"], "stop(ego)")
        self.assertFalse(candidates["continue(ego)"]["feasible"])
        self.assertIn(
            "red traffic light tl_1",
            candidates["continue(ego)"]["rejection_reason"],
        )
        self.assertTrue(candidates["stop(ego)"]["feasible"])

    def test_speed_limit_rejects_moving_candidates(self) -> None:
        """An over-limit ego can still stop, but cannot continue or rotate."""
        world = make_world(
            vehicles=[
                {"id": "ego", "role": "ego", "position": [0.0, 0.0],
                 "velocity": [40.0, 0.0], "speed_limit": 30.0},
            ],
            pedestrians=[],
            traffic_lights=[],
        )

        trace = self.engine.decide(world, PROFILE, trace_id="av_speed")
        candidates = self._candidates(trace)

        self.assertEqual(trace["selected"], "stop(ego)")
        self.assertIn(
            "speed 40.0 exceeds limit 30.0",
            candidates["continue(ego)"]["rejection_reason"],
        )
        self.assertTrue(candidates["stop(ego)"]["feasible"])


if __name__ == "__main__":
    unittest.main()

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
"""Maze domain end-to-end tests (Section 18).

Verifies ANYA can be dropped in the middle of a maze and find her way out
using only spatiotemporal reasoning: recognition, Thought Copy projection,
constraint evaluation, and explainable trace. No pathfinding (A*), no
learned policy — pure constraint-driven thinking.
"""

import unittest

from domains.maze import (
    PROFILE,
    make_world,
    DEFAULT_MAZE,
)
from domains.maze.objects import DEFAULT_START_POS
from domains.maze.actions import apply_candidate
from core.copy import copy_world
from core.engine import ThoughtEngine, EngineConfig
from core.memory import MemorySystem
from domains.maze.constraints import evaluate_candidate
from trace.log import candidate_action


class MazeNavigationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.memory = MemorySystem()
        self.engine = ThoughtEngine(
            PROFILE, self.memory, EngineConfig(horizon=5, max_projections=1000)
        )

    def test_start_is_in_middle_of_maze(self) -> None:
        """Anya is dropped in the middle of the maze, not at the edge."""
        rows = len(DEFAULT_MAZE)
        cols = len(DEFAULT_MAZE[0])
        mid_row, mid_col = rows // 2, cols // 2
        self.assertEqual(DEFAULT_START_POS, (mid_row, mid_col - 1))

    def test_anya_finds_the_exit_from_the_middle(self) -> None:
        """Dropped at the centre, anya must reach the exit."""
        world = make_world()
        start = world.context["agent_pos"]
        exit_pos = world.context["exit_pos"]
        self.assertNotEqual(start, exit_pos)

        for _step in range(60):
            trace = self.engine.decide(world, PROFILE, trace_id=f"maze_{_step}")
            selected_id = trace.get("selected")
            self.assertIsNotNone(
                selected_id,
                msg=f"Anya got stuck at {world.context['agent_pos']}: "
                f"{trace.get('reason')}",
            )
            selected = next(
                c for c in trace["candidates"] if c.get("action_id") == selected_id
            )
            apply_candidate(world, candidate_action(selected))
            if world.context["agent_pos"] == exit_pos:
                break

        self.assertEqual(world.context["agent_pos"], exit_pos)
        self.assertEqual(world.context["agent_pos"], world.context["exit_pos"])

    def test_original_world_never_mutated_during_projection(self) -> None:
        """Copy-before-commit: the real world is untouched by thinking."""
        world = make_world()
        before = (world.context["agent_pos"],)
        self.engine.decide(world, PROFILE, trace_id="immutability")
        self.assertEqual(world.context["agent_pos"], before[0])

    def test_wall_collision_is_hard_infeasible(self) -> None:
        """Moving into a wall is rejected as a hard constraint.

        generate_candidates statically prunes wall moves, so move_up from
        (5,4) -> (4,4) (a wall) is never generated. We additionally confirm
        the constraint layer rejects a forced wall move on a Thought Copy.
        """
        world = make_world()
        world.context["agent_pos"] = (5, 4)
        agent = [o for o in world.objects.values() if o.class_name == "agent"][0]
        agent.domain_state["row"] = 5
        agent.domain_state["col"] = 4
        agent.domain_state["position"] = [5, 4]
        agent.space = {"position": [5, 4]}

        from domains.maze.actions import generate_candidates
        cands = generate_candidates(world, "agent_0")
        # move_up from (5,4) -> (4,4) is a wall; statically pruned, never generated.
        move_up_ids = [c["action_id"] for c in cands if c["action_id"] == "move_up"]
        self.assertEqual(move_up_ids, [], "wall move must be pruned at generation")

        # Belt-and-suspenders: force a wall move onto a Thought Copy and confirm
        # the constraint layer marks it infeasible with a hard violation.
        from domains.maze.constraints import bfs_distance_to_exit
        forced = {
            "action_id": "move_up",
            "action": "move_up",
            "agent_id": "agent_0",
            "parameters": {
                "from_row": 5, "from_col": 4,
                "to_row": 4, "to_col": 4,
                "direction": "up",
            },
        }
        projected = copy_world(world)
        apply_candidate(projected, forced)
        result = evaluate_candidate(projected, forced, "explore")
        self.assertFalse(result["feasible"])
        self.assertTrue(result["hard_violations"])

    def test_unreachable_exit_is_max_distance_cost(self) -> None:
        """When the exit cannot be reached, distance cost is maximal (1.0)."""
        from domains.maze.constraints import bfs_distance_to_exit

        # A small maze where the agent is walled off from the exit.
        maze = [
            ["#", "#", "#"],
            ["#", "A", "#"],
            ["#", "#", "E"],
        ]
        self.assertIsNone(bfs_distance_to_exit(maze, (1, 1), (2, 2)))

        # evaluate_candidate on a Thought Copy whose exit is unreachable.
        world = make_world(maze=maze, start_pos=(1, 1))
        world.context["exit_pos"] = (2, 2)
        agent = [o for o in world.objects.values() if o.class_name == "agent"][0]
        agent.domain_state["row"] = 1
        agent.domain_state["col"] = 1
        agent.domain_state["position"] = [1, 1]
        agent.space = {"position": [1, 1]}

        forced = {
            "action_id": "stop",
            "action": "stop",
            "agent_id": "agent_0",
            "parameters": {"from_row": 1, "from_col": 1, "to_row": 1, "to_col": 1, "direction": "stop"},
        }
        projected = copy_world(world)
        apply_candidate(projected, forced)
        result = evaluate_candidate(projected, forced, "explore")
        self.assertEqual(result["cost_breakdown"]["distance_to_exit"], 1.0 * 0.7)


if __name__ == "__main__":
    unittest.main()

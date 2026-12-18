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
"""Maze and tic-tac-toe spatiotemporal regression tests."""

from __future__ import annotations

import unittest

from core.copy import copy_world
from domains.maze import make_world
from domains.maze.actions import apply_candidate, generate_candidates
from domains.maze.constraints import (
    CONSTRAINTS,
    bfs_distance_to_exit,
    evaluate_candidate,
)
from domains.maze.modes import MODES
from domains.maze.reader import MazeReader
from domains.tictactoe.objects import make_cell_object, make_mark_object


class MazeRegressionTests(unittest.TestCase):
    def test_make_world_syncs_explicit_start_pos(self) -> None:
        maze = [["#", "#", "#"], ["#", "A", "#"], ["#", ".", "E"]]
        world = make_world(maze=maze, start_pos=(2, 1))
        agent = world.objects["agent_0"]
        self.assertEqual(world.context["agent_pos"], (2, 1))
        self.assertEqual(
            (agent.domain_state["row"], agent.domain_state["col"]), (2, 1)
        )
        self.assertEqual(agent.domain_state["position"], [2, 1])
        self.assertEqual(agent.space, {"position": [2, 1]})

    def test_bfs_handles_ragged_rows(self) -> None:
        maze = [
            ["#", "#", "#"],
            ["#", ".", "E"],
            ["#", ".", "."],
            ["#"],
        ]
        self.assertEqual(bfs_distance_to_exit(maze, (1, 1), (1, 2)), 1)
        self.assertIsNone(bfs_distance_to_exit(maze, (0, 0), (1, 2)))

    def test_generate_candidates_prunes_out_of_bounds(self) -> None:
        maze = [["A", ".", "E"]]
        world = make_world(maze=maze, start_pos=(0, 0))
        ids = [c["action_id"] for c in generate_candidates(world, "agent_0")]
        self.assertEqual(ids, ["move_right", "stop"])

    def test_unreachable_exit_cost_matches_breakdown(self) -> None:
        maze = [["#", "#", "#"], ["#", "A", "#"], ["#", "#", "E"]]
        world = make_world(maze=maze, start_pos=(1, 1))
        forced = {
            "action_id": "stop",
            "action": "stop",
            "agent_id": "agent_0",
            "parameters": {
                "from_row": 1,
                "from_col": 1,
                "to_row": 1,
                "to_col": 1,
                "direction": "stop",
            },
        }
        projected = copy_world(world)
        apply_candidate(projected, forced)
        result = evaluate_candidate(projected, forced, "explore")
        self.assertEqual(result["cost_breakdown"]["distance_to_exit"], 0.7)
        self.assertAlmostEqual(
            result["cost"], sum(result["cost_breakdown"].values()), places=6
        )

    def test_mode_constraints_exist(self) -> None:
        defined = {c.id for c in CONSTRAINTS}
        for mode in MODES.values():
            for constraint_id in mode.constraints:
                self.assertIn(constraint_id, defined)

    def test_reader_degrades_on_malformed_input(self) -> None:
        result = MazeReader().read([1, 2, 3], {})
        self.assertTrue(result.degraded)
        self.assertTrue(result.errors)
        self.assertGreater(len(result.objects), 0)


class TicTacToePhysicsRegressionTests(unittest.TestCase):
    def test_marks_and_cells_carry_grid_space(self) -> None:
        mark = make_mark_object("mark_X_1", "X", "1")
        cell = make_cell_object("9")
        self.assertEqual(mark.space, {"position": [0.0, 0.0]})
        self.assertEqual(cell.space, {"position": [2.0, 2.0]})


if __name__ == "__main__":
    unittest.main()

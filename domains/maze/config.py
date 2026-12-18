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
"""Maze domain configuration and DomainProfile implementation (Section 18.4).

Classical maze domain: no alpha-beta, no transposition tables, no learned
policy. Thinking happens through recognition, Thought Copy projection,
constraint evaluation, and explainable trace.
"""

from typing import Any

from core.book import ObjectBook
from core.copy import WorldState
from core.goal import Goal
from core.profile import ActionSchema, DomainProfile
from domains.maze.actions import apply_candidate, generate_candidates
from domains.maze.constraints import CONSTRAINTS, evaluate_candidate
from domains.maze.fail_safe import freeze_at_position
from domains.maze.modes import MODES, fallback_modes
from domains.maze.objects import DEFAULT_MAZE, DEFAULT_START_POS
from domains.maze.reader import MazeReader


def make_book() -> ObjectBook:
    """Build an ObjectBook with maze concepts."""
    from core.book import Concept

    concepts = [
        Concept(
            name="wall",
            version=1,
            status="active",
            source="human_taught",
            class_type="object",
            signature_templates={},
            signature_valid={},
            signature_weights={},
            distance_threshold=0.3,
            min_confidence=0.5,
            properties={"symbol": "#", "is_wall": True},
            allowed_actions=[],
            human_rule=None,
            recognizer_spec=None,
        ),
        Concept(
            name="agent",
            version=1,
            status="active",
            source="human_taught",
            class_type="agent",
            signature_templates={},
            signature_valid={},
            signature_weights={},
            distance_threshold=0.3,
            min_confidence=0.5,
            properties={"symbol": "A", "is_agent": True},
            allowed_actions=["move_up", "move_down", "move_left", "move_right", "stop"],
            human_rule=None,
            recognizer_spec=None,
        ),
        Concept(
            name="exit",
            version=1,
            status="active",
            source="human_taught",
            class_type="context_fact",
            signature_templates={},
            signature_valid={},
            signature_weights={},
            distance_threshold=0.3,
            min_confidence=0.5,
            properties={"symbol": "E", "is_exit": True},
            allowed_actions=[],
            human_rule=None,
            recognizer_spec=None,
        ),
    ]
    return ObjectBook(concepts)


def make_world(
    maze: list = None,
    start_pos: tuple = None,
) -> WorldState:
    """Build a WorldState from a maze array."""
    reader = MazeReader()
    if maze is None:
        maze = DEFAULT_MAZE
    if start_pos is None:
        start_pos = DEFAULT_START_POS

    result = reader.read(maze, {})
    objects = {obj.id: obj for obj in result.objects}

    # Keep the agent's object state and context position consistent.  When
    # ``start_pos`` is omitted, honor the agent cell read from the maze (or
    # the reader's default); when provided, place the agent there explicitly.
    if start_pos is None:
        agent = objects.get("agent_0")
        if agent is not None:
            start_pos = (
                agent.domain_state["row"],
                agent.domain_state["col"],
            )
        else:
            start_pos = DEFAULT_START_POS
    else:
        start_pos = tuple(start_pos)
        agent = objects.get("agent_0")
        if agent is not None:
            ar, ac = start_pos
            agent.domain_state["row"] = ar
            agent.domain_state["col"] = ac
            agent.domain_state["position"] = [ar, ac]
            agent.space = {"position": [ar, ac]}

    # Find the first exit position (ragged-row safe).
    exit_pos = None
    for r, row in enumerate(maze):
        for c, cell in enumerate(row):
            if cell == "E":
                exit_pos = (r, c)
                break
        if exit_pos is not None:
            break

    return WorldState(
        world_id="maze_0",
        parent_world_id=None,
        step=0,
        time_step=1.0,
        timestamp=0.0,
        domain="maze",
        time_model="discrete",
        mode="explore",
        objects=objects,
        agents={},
        context={
            "maze": maze,
            "agent_pos": start_pos,
            "exit_pos": exit_pos,
            "reader_errors": result.errors,
        },
        goals=[
            Goal(
                id="goal_exit",
                description="reach the exit",
                mode="explore",
                created_by="domain",
                success_condition="agent position equals exit position",
            )
        ],
        constraints=list(CONSTRAINTS),
        attachments={},
    )


class MazeProfile(DomainProfile):
    """DomainProfile for maze (Section 18.4)."""

    def __init__(self) -> None:
        super().__init__(
            name="maze",
            state_schema={
                "fields": ["symbol", "position", "row", "col", "is_wall", "is_exit", "is_agent"],
            },
            state_space="grid",
            time_kind="discrete",
            signature_channels={},
            relation_vocabulary={},
            action_schemas=[
                ActionSchema(
                    name="move_up",
                    primitive="move",
                    parameters={"from_square": "Coord", "to_square": "Coord", "direction": "Direction"},
                    supported_domains=["maze"],
                ),
                ActionSchema(
                    name="move_down",
                    primitive="move",
                    parameters={"from_square": "Coord", "to_square": "Coord", "direction": "Direction"},
                    supported_domains=["maze"],
                ),
                ActionSchema(
                    name="move_left",
                    primitive="move",
                    parameters={"from_square": "Coord", "to_square": "Coord", "direction": "Direction"},
                    supported_domains=["maze"],
                ),
                ActionSchema(
                    name="move_right",
                    primitive="move",
                    parameters={"from_square": "Coord", "to_square": "Coord", "direction": "Direction"},
                    supported_domains=["maze"],
                ),
                ActionSchema(
                    name="stop",
                    primitive="stop",
                    parameters={"from_square": "Coord", "to_square": "Coord", "direction": "Direction"},
                    supported_domains=["maze"],
                ),
            ],
            conflict_rules=[],
            policy_features={},
            teacher_predicates={},
            modes=dict(MODES),
            constraints=list(CONSTRAINTS),
            constraint_precedence=["legality", "navigation", "safety"],
            fail_safe="freeze_at_position",
            configuration={
                "unknown_policy": "strict",
                "budget_ms": 1000,
            },
        )

    def make_book(self) -> ObjectBook:
        return make_book()

    def find_at_risk(self, world: WorldState) -> str | None:
        """Find if the agent is in danger (adjacent to walls on multiple sides)."""
        ctx = world.context or {}
        agent_pos = ctx.get("agent_pos")
        maze = ctx.get("maze")
        if agent_pos is None or maze is None:
            return None
        r, c = agent_pos
        adjacent = [(r-1, c), (r+1, c), (r, c-1), (r, c+1)]
        wall_count = sum(1 for p in adjacent if is_wall_from_maze(maze, p))
        if wall_count >= 3:
            return "agent_0"
        return None

    def generate_candidates(
        self, world: WorldState, agent_id: str
    ) -> list:
        return generate_candidates(world, agent_id)

    def fallback_modes(self, current_mode: str) -> list:
        return fallback_modes(current_mode)

    def evaluate_candidate(
        self, projected: WorldState, candidate: dict, mode: str
    ) -> dict:
        return evaluate_candidate(projected, candidate, mode)

    def apply_candidate(self, world: WorldState, candidate: dict) -> None:
        apply_candidate(world, candidate)

    def invoke_fail_safe(self, world: WorldState) -> dict:
        return freeze_at_position(world)

    def active_agent_ids(self, world: WorldState) -> list:
        return ["agent_0"]

    def predict_agent_action(
        self, world: WorldState, agent_id: str
    ) -> dict | None:
        """Deterministic opponent prediction - not used in maze (no opponents)."""
        return None

    def is_terminal(self, world: WorldState) -> bool:
        ctx = world.context or {}
        agent_pos = ctx.get("agent_pos")
        exit_pos = ctx.get("exit_pos")
        if agent_pos is None or exit_pos is None:
            return False
        return agent_pos == exit_pos

    def constraint_is_hard(self, constraint: Any, mode: str) -> bool:
        return bool(getattr(constraint, "hard", True))

    def conflict_is_hard(self, conflict_event: Any, mode: str) -> bool:
        severity = (
            conflict_event.get("severity", "hard")
            if isinstance(conflict_event, dict)
            else getattr(conflict_event, "severity", "hard")
        )
        return severity == "hard"

    def goal_deadline_exceeded(self, goal: Any, candidate: dict) -> bool:
        return False


def is_wall_from_maze(maze: list, pos: tuple) -> bool:
    """Check if a position is a wall in the maze array."""
    r, c = pos
    if r < 0 or r >= len(maze) or c < 0 or c >= len(maze[r]):
        return True
    return maze[r][c] == "#"


PROFILE = MazeProfile()

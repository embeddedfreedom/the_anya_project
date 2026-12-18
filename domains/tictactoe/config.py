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
"""Tic-Tac-Toe domain configuration and DomainProfile implementation (Section 18.4).

Classical Tic-Tac-Toe profile: no alpha-beta, no transposition tables, no
opening book, no tablebases. Thinking happens through recognition, Thought
Copy projection, constraint evaluation, and explainable trace.
"""

from typing import Any

from core.book import ObjectBook
from core.copy import WorldState
from core.goal import Goal
from core.profile import ActionSchema, DomainProfile
from domains.tictactoe.actions import apply_candidate, generate_candidates
from domains.tictactoe.constraints import CONSTRAINTS, evaluate_candidate
from domains.tictactoe.fail_safe import game_over
from domains.tictactoe.modes import MODES, fallback_modes
from domains.tictactoe.objects import OBJECT_CLASSES
from domains.tictactoe.reader import DEFAULT_BOARD, TicTacToeReader


def make_book() -> ObjectBook:
    return ObjectBook(list(OBJECT_CLASSES))


def make_world(
    board: list[str | None] | None = None,
    side_to_move: str = "X",
) -> WorldState:
    reader = TicTacToeReader()
    result = reader.read(board if board is not None else DEFAULT_BOARD, {})
    objects = {obj.id: obj for obj in result.objects}
    return WorldState(
        world_id="world_0",
        parent_world_id=None,
        step=0,
        time_step=1.0,
        timestamp=0.0,
        domain="tictactoe",
        time_model="discrete",
        mode="normal",
        objects=objects,
        agents={},
        context={
            "side_to_move": side_to_move,
            "reader_errors": result.errors,
        },
        goals=[
            Goal(
                id="goal_1",
                description="get three marks in a row",
                mode="normal",
                created_by="domain",
                success_condition="three own marks in a winning line",
            )
        ],
        constraints=list(CONSTRAINTS),
        attachments={},
    )


class TicTacToeProfile(DomainProfile):
    """DomainProfile for Tic-Tac-Toe (Section 18.4)."""

    def __init__(self) -> None:
        super().__init__(
            name="tictactoe",
            state_schema={
                "fields": ["piece_type", "color", "square", "has_moved"],
            },
            state_space="grid",
            time_kind="discrete",
            signature_channels={},
            relation_vocabulary={},
            action_schemas=[
                ActionSchema(
                    name="move",
                    primitive="move",
                    parameters={
                        "color": "Color",
                        "square": "Square",
                        "mark_id": "ObjectId",
                    },
                    supported_domains=["tictactoe"],
                ),
            ],
            conflict_rules=[],
            policy_features={},
            teacher_predicates={},
            modes=dict(MODES),
            constraints=list(CONSTRAINTS),
            constraint_precedence=["legality", "strategic"],
            fail_safe="game_over",
            configuration={
                "unknown_policy": "strict",
                "budget_ms": 1000,
            },
        )

    def make_book(self) -> ObjectBook:
        return make_book()

    def find_at_risk(self, world: WorldState) -> str | None:
        """Find a mark whose side is about to lose (opponent one move from win)."""
        from domains.tictactoe.actions import empty_cells, has_won
        from core.copy import copy_world

        side = world.context.get("side_to_move", "X")
        opponent = "O" if side == "X" else "X"
        # If opponent has a winning move available, our side is at risk.
        for square in empty_cells(world):
            proj = copy_world(world)
            proj.context["side_to_move"] = opponent
            from domains.tictactoe.objects import make_mark_object
            mark_id = f"mark_{opponent}_{square}"
            proj.objects[mark_id] = make_mark_object(mark_id, opponent, square, True)
            cell_id = "cell_" + square
            if cell_id in proj.objects:
                proj.objects[cell_id].domain_state["occupied"] = True
                proj.objects[cell_id].domain_state["by"] = opponent
            if has_won(proj, opponent):
                # Return our own mark objects as at-risk.
                for obj in world.objects.values():
                    if obj.domain_state.get("color") == side:
                        return obj.id
        return None

    def generate_candidates(
        self, world: WorldState, agent_id: str
    ) -> list[dict[str, Any]]:
        return generate_candidates(world, agent_id)

    def fallback_modes(self, current_mode: str) -> list[str]:
        return fallback_modes(current_mode)

    def evaluate_candidate(
        self, projected: WorldState, candidate: dict[str, Any], mode: str
    ) -> dict[str, Any]:
        return evaluate_candidate(projected, candidate, mode)

    def apply_candidate(self, world: WorldState, candidate: dict[str, Any]) -> None:
        apply_candidate(world, candidate)

    def invoke_fail_safe(self, world: WorldState) -> dict[str, Any]:
        return game_over(world)

    def active_agent_ids(self, world: WorldState) -> list[str]:
        """Agents that act on the next projection step (turn-based)."""
        side = world.context.get("side_to_move")
        return [f"agent_{side}"] if side is not None else []

    def predict_agent_action(
        self, world: WorldState, agent_id: str
    ) -> dict[str, Any] | None:
        """Deterministic next action for the side to move during projection."""
        from domains.tictactoe.actions import choose_agent_move

        side = world.context.get("side_to_move")
        if side is None or agent_id != f"agent_{side}":
            return None
        return choose_agent_move(world, side)

    def is_terminal(self, world: WorldState) -> bool:
        from domains.tictactoe.actions import is_terminal

        return is_terminal(world)


PROFILE = TicTacToeProfile()

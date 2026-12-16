"""Chess domain configuration and DomainProfile implementation (Section 18.4).

Classical chess profile: no alpha-beta, no transposition tables, no opening
book, no tablebases. Thinking happens through recognition, Thought Copy
projection, constraint evaluation, and explainable trace.
"""

from typing import Any

from core.book import ObjectBook
from core.copy import WorldState
from core.goal import Goal
from core.profile import ActionSchema, DomainProfile
from domains.chess.actions import apply_candidate, generate_candidates
from domains.chess.constraints import CONSTRAINTS, evaluate_candidate
from domains.chess.fail_safe import resign_with_reason
from domains.chess.modes import MODES, fallback_modes
from domains.chess.objects import OBJECT_CLASSES
from domains.chess.reader import DEFAULT_SQUARES, ChessReader


def make_book() -> ObjectBook:
    return ObjectBook(list(OBJECT_CLASSES))


def make_world(
    board: list[dict[str, Any]] | None = None,
    squares: list[str] | None = None,
) -> WorldState:
    reader = ChessReader()
    result = reader.read(board, {"squares": squares or DEFAULT_SQUARES})
    objects = {obj.id: obj for obj in result.objects}
    return WorldState(
        world_id="world_0",
        parent_world_id=None,
        step=0,
        time_step=1.0,
        timestamp=0.0,
        domain="chess",
        time_model="discrete",
        mode="normal",
        objects=objects,
        agents={},
        context={
            "side_to_move": "white",
            "reader_errors": result.errors,
        },
        goals=[
            Goal(
                id="goal_1",
                description="checkmate opponent or win on material",
                mode="normal",
                created_by="domain",
                success_condition="opponent king in check with no legal move",
            )
        ],
        constraints=list(CONSTRAINTS),
        attachments={},
    )


class ChessProfile(DomainProfile):
    """DomainProfile for chess (Section 18.4)."""

    def __init__(self) -> None:
        super().__init__(
            name="chess",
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
                        "piece_id": "ObjectId",
                        "from_square": "Square",
                        "to_square": "Square",
                    },
                    supported_domains=["chess"],
                ),
            ],
            conflict_rules=[],
            policy_features={},
            teacher_predicates={},
            modes=dict(MODES),
            constraints=list(CONSTRAINTS),
            constraint_precedence=["legality", "strategic"],
            fail_safe="resign_with_reason",
            configuration={
                "unknown_policy": "strict",
                "budget_ms": 1000,
            },
        )

    def make_book(self) -> ObjectBook:
        return make_book()

    def find_at_risk(self, world: WorldState) -> str | None:
        """Find the king in check, or the most valuable exposed piece."""
        side = world.context.get("side_to_move", "white")
        from domains.chess.constraints import _find_king

        king_square = _find_king(world, side)
        if king_square is not None:
            # Return the king object id if in check.
            from domains.chess.constraints import _square_attacked
            attacker = "black" if side == "white" else "white"
            if _square_attacked(world, king_square, attacker):
                for obj in world.objects.values():
                    if obj.domain_state.get("square") == king_square:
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
        return resign_with_reason(world)


PROFILE = ChessProfile()

"""Chess action schemas: ``move`` (piece to square) (Section 10.3).

Move generation is domain-specific: piece movement rules, legality
(king not in check), and capture semantics. The core never assumes geometry.
"""

from typing import Any

from core.copy import WorldState

SUPPORTED_ACTIONS = ["move"]


def square_to_coords(square: str) -> tuple[int, int]:
    """Convert algebraic square (e.g. 'e4') to (file, rank) 0-indexed."""
    return (ord(square[0]) - ord("a"), int(square[1]) - 1)


def coords_to_square(file: int, rank: int) -> str:
    return chr(ord("a") + file) + str(rank + 1)


def piece_at(world: WorldState, square: str) -> Any | None:
    for obj in world.objects.values():
        state = obj.domain_state
        if state.get("square") == square and state.get("kind") != "square":
            return obj
    return None


def occupied_by(world: WorldState, square: str, color: str) -> Any | None:
    p = piece_at(world, square)
    if p is not None and p.domain_state.get("color") == color:
        return p
    return None


def generate_candidates(world: WorldState, agent_id: str) -> list[dict[str, Any]]:
    """Generate legal-ish move candidates for the side to move.

    Static preconditions (piece belongs to side, destination not friendly)
    are checked here; deeper legality (king not in check) is evaluated
    during projection on the Thought Copy.
    """
    side = world.context.get("side_to_move", "white")
    candidates: list[dict[str, Any]] = []

    # Movement offsets by piece type.
    move_offsets = {
        "pawn": [],
        "knight": [(2, 1), (2, -1), (-2, 1), (-2, -1),
                   (1, 2), (1, -2), (-1, 2), (-1, -2)],
        "bishop": [],
        "rook": [],
        "queen": [],
        "king": [(1, 0), (-1, 0), (0, 1), (0, -1),
                 (1, 1), (1, -1), (-1, 1), (-1, -1)],
    }

    for obj in world.objects.values():
        state = obj.domain_state
        if state.get("color") != side:
            continue
        ptype = state.get("piece_type")
        square = state.get("square")
        if ptype not in move_offsets or square is None:
            continue
        f, r = square_to_coords(square)

        # Sliding pieces: generate along rays.
        if ptype in ("bishop", "rook", "queen"):
            if ptype == "bishop":
                dirs = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
            elif ptype == "rook":
                dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
            else:
                dirs = [(1, 0), (-1, 0), (0, 1), (0, -1),
                        (1, 1), (1, -1), (-1, 1), (-1, -1)]
            for df, dr in dirs:
                for dist in range(1, 8):
                    nf, nr = f + df * dist, r + dr * dist
                    if not (0 <= nf < 8 and 0 <= nr < 8):
                        break
                    target = coords_to_square(nf, nr)
                    occ = occupied_by(world, target, side)
                    if occ is not None:
                        break  # blocked by friendly piece
                    candidates.append({
                        "action_id": f"move({obj.id} -> {target})",
                        "action": "move",
                        "piece_id": obj.id,
                        "from_square": square,
                        "to_square": target,
                        "agent_id": agent_id,
                    })
                    if occ is not None and occ.domain_state.get("color") != side:
                        break  # captured, stop ray
        elif ptype == "knight":
            for df, dr in move_offsets["knight"]:
                nf, nr = f + df, r + dr
                if not (0 <= nf < 8 and 0 <= nr < 8):
                    continue
                target = coords_to_square(nf, nr)
                occ = occupied_by(world, target, side)
                if occ is not None:
                    continue
                candidates.append({
                    "action_id": f"move({obj.id} -> {target})",
                    "action": "move",
                    "piece_id": obj.id,
                    "from_square": square,
                    "to_square": target,
                    "agent_id": agent_id,
                })
        elif ptype == "pawn":
            dir_ = -1 if side == "white" else 1
            start_rank = 6 if side == "white" else 1
            # Forward one step.
            fwd = coords_to_square(f, r + dir_)
            if 0 <= r + dir_ < 8 and piece_at(world, fwd) is None:
                candidates.append({
                    "action_id": f"move({obj.id} -> {fwd})",
                    "action": "move",
                    "piece_id": obj.id,
                    "from_square": square,
                    "to_square": fwd,
                    "agent_id": agent_id,
                })
                # Forward two from starting rank.
                if r == start_rank:
                    fwd2 = coords_to_square(f, r + 2 * dir_)
                    if piece_at(world, fwd2) is None:
                        candidates.append({
                            "action_id": f"move({obj.id} -> {fwd2})",
                            "action": "move",
                            "piece_id": obj.id,
                            "from_square": square,
                            "to_square": fwd2,
                            "agent_id": agent_id,
                        })
            # Captures.
            for df in (-1, 1):
                cap = coords_to_square(f + df, r + dir_)
                if 0 <= f + df < 8 and 0 <= r + dir_ < 8:
                    occ = occupied_by(world, cap, side)
                    if occ is not None and occ.domain_state.get("color") != side:
                        candidates.append({
                            "action_id": f"move({obj.id} -> {cap})",
                            "action": "move",
                            "piece_id": obj.id,
                            "from_square": square,
                            "to_square": cap,
                            "agent_id": agent_id,
                            "capture": occ.id,
                        })

    # Sort deterministically by action_id.
    candidates.sort(key=lambda c: c["action_id"])
    return candidates


def apply_candidate(world: WorldState, candidate: dict[str, Any]) -> None:
    """Apply a move to a Thought Copy (mutates copy only)."""
    piece_id = candidate["piece_id"]
    to_square = candidate["to_square"]
    piece = world.objects[piece_id]
    piece.domain_state["square"] = to_square
    piece.domain_state["has_moved"] = True

    # Remove captured piece if any.
    capture_id = candidate.get("capture")
    if capture_id and capture_id in world.objects:
        del world.objects[capture_id]

    # Switch side to move.
    world.context["side_to_move"] = (
        "black" if world.context.get("side_to_move") == "white" else "white"
    )

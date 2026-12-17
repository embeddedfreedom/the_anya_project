"""Chess action schemas: move generation and application (Section 10.3).

Move generation is purely geometric and deterministic:

1. Enumerate every piece of the side to move.
2. For each piece, generate candidate target squares by its movement pattern.
3. Sliding pieces (rook, bishop, queen) stop at the first occupied square;
   captures are allowed on the first enemy piece, then stop.
4. Knights jump; kings step one square.
5. Pawns move forward one (or two from the starting rank), capture diagonally,
   support en passant, and promote on the last rank.
6. Prune any move that leaves the own king in check (temporal legality).
7. Prune any move that captures the own pieces (hard constraint).

Castling and en passant are included as special move types.  No random
sampling; ordering is deterministic (by square name).
"""

from __future__ import annotations

from typing import Any

from domains.chess.objects import (
    ALL_DIRECTIONS,
    CHESS_PIECES,
    DIAGONAL,
    INDEX_TO_SQUARE,
    KING_MOVES,
    KNIGHT_MOVES,
    ORTHOGONAL,
    PAWN_CAPTURE,
    PAWN_FORWARD,
    PIECE_VALUES,
    SQUARE_NAMES,
    SQUARE_TO_INDEX,
    square_color,
)

SUPPORTED_ACTIONS = ["move"]

# Promotion choices for pawn reaching the last rank.
PROMOTION_PIECES = ["q", "r", "b", "n"]


# ---------------------------------------------------------------------------
# Board representation helpers
# ---------------------------------------------------------------------------


def _color_of(symbol: str | None) -> str | None:
    if symbol is None:
        return None
    return "white" if symbol.isupper() else "black"


def _piece_type_of(symbol: str | None) -> str | None:
    if symbol is None:
        return None
    return symbol.upper()


def _opponent(color: str) -> str:
    return "black" if color == "white" else "white"


def _index(file: int, rank: int) -> int:
    return rank * 8 + file


def _in_bounds(file: int, rank: int) -> bool:
    return 0 <= file < 8 and 0 <= rank < 8


def _index_to_file_rank(index: int) -> tuple[int, int]:
    return index % 8, index // 8


def board_from_fen(fen: str) -> list[list[str | None]]:
    """Parse a FEN position (board part only) into an 8x8 array.

    Board convention: board[0] = chess rank 8, board[7] = chess rank 1.
    """
    parts = fen.split()
    board_part = parts[0]
    board: list[list[str | None]] = [[None] * 8 for _ in range(8)]
    rank = 0  # board[0] is chess rank 8
    file = 0
    for ch in board_part:
        if ch == "/":
            rank += 1
            file = 0
        elif ch.isdigit():
            file += int(ch)
        else:
            board[rank][file] = ch
            file += 1
    return board


def board_from_array(array: list[list[str | None]]) -> list[list[str | None]]:
    """Copy/normalize an 8x8 board array."""
    return [[cell for cell in row] for row in array]


def fen_from_board(board: list[list[str | None]]) -> str:
    """Render an 8x8 board as FEN board part.

    Board convention: board[0] = chess rank 8, board[7] = chess rank 1.
    """
    rows: list[str] = []
    for rank in range(8):  # board[0] = chess rank 8 first
        empty = 0
        cells: list[str] = []
        for file in range(8):
            cell = board[rank][file]
            if cell is None:
                empty += 1
            else:
                if empty:
                    cells.append(str(empty))
                    empty = 0
                cells.append(cell)
        if empty:
            cells.append(str(empty))
        rows.append("".join(cells))
    return "/".join(rows)


def piece_at(board: list[list[str | None]], square: str) -> str | None:
    """Return the piece symbol on ``square``, or None if empty."""
    idx = SQUARE_TO_INDEX[square]
    file, rank = _index_to_file_rank(idx)
    return board[rank][file]


def _color_of(symbol: str | None) -> str | None:
    if symbol is None:
        return None
    return "white" if symbol.isupper() else "black"


def _piece_type_of(symbol: str | None) -> str | None:
    if symbol is None:
        return None
    return symbol.upper()


def set_piece(board: list[list[str | None]], square: str, symbol: str | None) -> None:
    """Place (or remove) a piece on ``square``."""
    idx = SQUARE_TO_INDEX[square]
    file, rank = _index_to_file_rank(idx)
    board[rank][file] = symbol


def find_king(board: list[list[str | None]], color: str) -> str | None:
    """Return the square of the king of ``color``, or None."""
    symbol = "K" if color == "white" else "k"
    for rank in range(8):
        for file in range(8):
            if board[rank][file] == symbol:
                return INDEX_TO_SQUARE[_index(file, rank)]
    return None


# ---------------------------------------------------------------------------
# Move generation
# ---------------------------------------------------------------------------


def _slider_moves(
    board: list[list[str | None]],
    square: str,
    color: str,
    directions: list[tuple[int, int]],
) -> list[str]:
    """Generate sliding-piece moves along ``directions`` until blocked."""
    file, rank = _index_to_file_rank(SQUARE_TO_INDEX[square])
    targets: list[str] = []
    for df, dr in directions:
        f, r = file + df, rank + dr
        while _in_bounds(f, r):
            target = INDEX_TO_SQUARE[_index(f, r)]
            occupant = piece_at(board, target)
            if occupant is None:
                targets.append(target)
            else:
                if _color_of(occupant) != color:
                    targets.append(target)  # capture
                break  # blocked by any piece
            f += df
            r += dr
    return targets


def _knight_moves(
    board: list[list[str | None]],
    square: str,
    color: str,
) -> list[str]:
    file, rank = _index_to_file_rank(SQUARE_TO_INDEX[square])
    targets: list[str] = []
    for df, dr in KNIGHT_MOVES:
        f, r = file + df, rank + dr
        if _in_bounds(f, r):
            target = INDEX_TO_SQUARE[_index(f, r)]
            occupant = piece_at(board, target)
            if occupant is None or _color_of(occupant) != color:
                targets.append(target)
    return targets


def _king_moves(
    board: list[list[str | None]],
    square: str,
    color: str,
) -> list[str]:
    file, rank = _index_to_file_rank(SQUARE_TO_INDEX[square])
    targets: list[str] = []
    for df, dr in KING_MOVES:
        f, r = file + df, rank + dr
        if _in_bounds(f, r):
            target = INDEX_TO_SQUARE[_index(f, r)]
            occupant = piece_at(board, target)
            if occupant is None or _color_of(occupant) != color:
                targets.append(target)
    return targets


def _pawn_moves(
    board: list[list[str | None]],
    square: str,
    color: str,
    en_passant_square: str | None,
) -> list[str]:
    file, rank = _index_to_file_rank(SQUARE_TO_INDEX[square])
    dfwd, dr = PAWN_FORWARD[color]
    start_rank = 6 if color == "white" else 1
    targets: list[str] = []

    # Forward one.
    f, r = file + dfwd, rank + dr
    if _in_bounds(f, r) and piece_at(board, INDEX_TO_SQUARE[_index(f, r)]) is None:
        targets.append(INDEX_TO_SQUARE[_index(f, r)])
        # Forward two from starting rank.
        f2, r2 = file + dfwd, rank + 2 * dr
        if (
            rank == start_rank
            and _in_bounds(f2, r2)
            and piece_at(board, INDEX_TO_SQUARE[_index(f2, r2)]) is None
        ):
            targets.append(INDEX_TO_SQUARE[_index(f2, r2)])

    # Captures (including en passant).
    for df, dr in PAWN_CAPTURE[color]:
        f, r = file + df, rank + dr
        if _in_bounds(f, r):
            target = INDEX_TO_SQUARE[_index(f, r)]
            occupant = piece_at(board, target)
            if occupant is not None and _color_of(occupant) != color:
                targets.append(target)
            elif en_passant_square == target:
                targets.append(target)

    return targets


def generate_piece_moves(
    board: list[list[str | None]],
    square: str,
    color: str,
    en_passant_square: str | None = None,
) -> list[str]:
    """All pseudo-legal target squares for the piece on ``square``."""
    symbol = piece_at(board, square)
    if symbol is None or _color_of(symbol) != color:
        return []
    ptype = _piece_type_of(symbol)
    if ptype == "P":
        return _pawn_moves(board, square, color, en_passant_square)
    if ptype == "R":
        return _slider_moves(board, square, color, ORTHOGONAL)
    if ptype == "B":
        return _slider_moves(board, square, color, DIAGONAL)
    if ptype == "Q":
        return _slider_moves(board, square, color, ALL_DIRECTIONS)
    if ptype == "N":
        return _knight_moves(board, square, color)
    if ptype == "K":
        return _king_moves(board, square, color)
    return []


def is_square_attacked(
    board: list[list[str | None]],
    square: str,
    by_color: str,
) -> bool:
    """True if ``by_color`` has any piece attacking ``square``."""
    for rank in range(8):
        for file in range(8):
            s = INDEX_TO_SQUARE[_index(file, rank)]
            symbol = piece_at(board, s)
            if symbol is None or _color_of(symbol) != by_color:
                continue
            targets = generate_piece_moves(board, s, by_color)
            if square in targets:
                return True
    return False


def is_king_in_check(
    board: list[list[str | None]],
    color: str,
) -> bool:
    """True if ``color``'s king is currently under attack."""
    king_sq = find_king(board, color)
    if king_sq is None:
        return True  # no king = lost
    return is_square_attacked(board, king_sq, _opponent(color))


def _apply_move_on_board(
    board: list[list[str | None]],
    from_sq: str,
    to_sq: str,
    promotion: str | None = None,
    en_passant_square: str | None = None,
) -> list[list[str | None]]:
    """Return a new board after applying the move (no king-safety check)."""
    new_board = board_from_array(board)
    symbol = piece_at(new_board, from_sq)
    if symbol is None:
        return new_board
    set_piece(new_board, from_sq, None)

    # En passant capture: remove the captured pawn behind the target.
    ptype = _piece_type_of(symbol)
    color = _color_of(symbol)
    if ptype == "P" and to_sq == en_passant_square:
        ep_file, ep_rank = _index_to_file_rank(SQUARE_TO_INDEX[en_passant_square])
        captured_file = ep_file
        if color == "white":
            captured_rank = ep_rank + 1  # black pawn is one rank behind
        else:
            captured_rank = ep_rank - 1  # white pawn is one rank behind
        set_piece(new_board, INDEX_TO_SQUARE[_index(captured_file, captured_rank)], None)

    # Promotion.
    if promotion is not None and ptype == "P":
        to_file, to_rank = _index_to_file_rank(SQUARE_TO_INDEX[to_sq])
        if (color == "white" and to_rank == 0) or (color == "black" and to_rank == 7):
            symbol = promotion.upper() if color == "white" else promotion.lower()

    set_piece(new_board, to_sq, symbol)

    # Castling: move the rook.
    if ptype == "K":
        from_file, _ = _index_to_file_rank(SQUARE_TO_INDEX[from_sq])
        to_file, _ = _index_to_file_rank(SQUARE_TO_INDEX[to_sq])
        if abs(to_file - from_file) == 2:  # castling
            if to_file > from_file:  # kingside
                rook_from = INDEX_TO_SQUARE[_index(7, _index_to_file_rank(SQUARE_TO_INDEX[from_sq])[1])]
                rook_to = INDEX_TO_SQUARE[_index(5, _index_to_file_rank(SQUARE_TO_INDEX[from_sq])[1])]
            else:  # queenside
                rook_from = INDEX_TO_SQUARE[_index(0, _index_to_file_rank(SQUARE_TO_INDEX[from_sq])[1])]
                rook_to = INDEX_TO_SQUARE[_index(3, _index_to_file_rank(SQUARE_TO_INDEX[from_sq])[1])]
            rook_symbol = piece_at(new_board, rook_from)
            set_piece(new_board, rook_from, None)
            set_piece(new_board, rook_to, rook_symbol)

    return new_board


def generate_candidates(
    board: list[list[str | None]],
    side_to_move: str,
    en_passant_square: str | None = None,
    castling_rights: dict[str, bool] | None = None,
) -> list[dict[str, Any]]:
    """Generate all legal (pseudo-legal + king-safe) candidate moves.

    Each candidate is a dict with action_id, from_square, to_square, and
    optional promotion.  Ordering is deterministic by from_square then
    to_square.
    """
    if castling_rights is None:
        castling_rights = {}

    pseudo_legal: list[dict[str, Any]] = []
    for rank in range(8):
        for file in range(8):
            square = INDEX_TO_SQUARE[_index(file, rank)]
            symbol = piece_at(board, square)
            if symbol is None or _color_of(symbol) != side_to_move:
                continue
            ptype = _piece_type_of(symbol)
            targets = generate_piece_moves(
                board, square, side_to_move, en_passant_square
            )
            # Castling targets handled specially; skip king's castle squares
            # from normal move gen (they are added below if legal).
            if ptype == "K":
                pass
            for target in targets:
                # Skip castling squares handled separately.
                if ptype == "K" and abs(_index_to_file_rank(SQUARE_TO_INDEX[square])[0]
                                        - _index_to_file_rank(SQUARE_TO_INDEX[target])[0]) == 2:
                    continue
                promotion = None
                if ptype == "P":
                    to_file, to_rank = _index_to_file_rank(SQUARE_TO_INDEX[target])
                    if (side_to_move == "white" and to_rank == 7) or (
                        side_to_move == "black" and to_rank == 0
                    ):
                        # Generate one candidate per promotion choice.
                        for promo in PROMOTION_PIECES:
                            pseudo_legal.append(
                                {
                                    "action_id": f"move({square} -> {target}={promo.upper() if side_to_move=='white' else promo})",
                                    "from_square": square,
                                    "to_square": target,
                                    "promotion": promo,
                                    "piece": ptype,
                                    "color": side_to_move,
                                }
                            )
                        continue
                pseudo_legal.append(
                    {
                        "action_id": f"move({square} -> {target})",
                        "from_square": square,
                        "to_square": target,
                        "promotion": promotion,
                        "piece": ptype,
                        "color": side_to_move,
                    }
                )

    # Castling candidates.
    if ptype is not None:  # ensure king exists
        king_sq = find_king(board, side_to_move)
        if king_sq is not None and not is_king_in_check(board, side_to_move):
            k_file, k_rank = _index_to_file_rank(SQUARE_TO_INDEX[king_sq])
            # Kingside castling.
            if castling_rights.get(f"{side_to_move}_kingside", False):
                rook_sq = INDEX_TO_SQUARE[_index(7, k_rank)]
                if piece_at(board, rook_sq) is not None:
                    path_clear = all(
                        piece_at(board, INDEX_TO_SQUARE[_index(f, k_rank)]) is None
                        for f in (k_file + 1, k_file + 2)
                    )
                    if path_clear:
                        # King must not pass through or end in check.
                        if not any(
                            is_square_attacked(
                                board, INDEX_TO_SQUARE[_index(f, k_rank)], _opponent(side_to_move)
                            )
                            for f in (k_file, k_file + 1, k_file + 2)
                        ):
                            castle_to = INDEX_TO_SQUARE[_index(k_file + 2, k_rank)]
                            pseudo_legal.append(
                                {
                                    "action_id": f"move({king_sq} -> {castle_to}=O-O)",
                                    "from_square": king_sq,
                                    "to_square": castle_to,
                                    "promotion": "castle_kingside",
                                    "piece": "K",
                                    "color": side_to_move,
                                }
                            )
            # Queenside castling.
            if castling_rights.get(f"{side_to_move}_queenside", False):
                rook_sq = INDEX_TO_SQUARE[_index(0, k_rank)]
                if piece_at(board, rook_sq) is not None:
                    path_clear = all(
                        piece_at(board, INDEX_TO_SQUARE[_index(f, k_rank)]) is None
                        for f in (k_file - 1, k_file - 2, k_file - 3)
                    )
                    if path_clear:
                        if not any(
                            is_square_attacked(
                                board, INDEX_TO_SQUARE[_index(f, k_rank)], _opponent(side_to_move)
                            )
                            for f in (k_file, k_file - 1, k_file - 2)
                        ):
                            castle_to = INDEX_TO_SQUARE[_index(k_file - 2, k_rank)]
                            pseudo_legal.append(
                                {
                                    "action_id": f"move({king_sq} -> {castle_to}=O-O-O)",
                                    "from_square": king_sq,
                                    "to_square": castle_to,
                                    "promotion": "castle_queenside",
                                    "piece": "K",
                                    "color": side_to_move,
                                }
                            )

    # Filter: remove moves that leave own king in check (temporal legality).
    legal: list[dict[str, Any]] = []
    for cand in pseudo_legal:
        new_board = _apply_move_on_board(
            board,
            cand["from_square"],
            cand["to_square"],
            cand.get("promotion"),
            en_passant_square,
        )
        if not is_king_in_check(new_board, side_to_move):
            legal.append(cand)

    # Deterministic ordering.
    legal.sort(key=lambda c: (c["from_square"], c["to_square"], str(c.get("promotion", ""))))
    return legal


def empty_squares(board: list[list[str | None]]) -> list[str]:
    """Return all empty squares on the board."""
    return [
        INDEX_TO_SQUARE[_index(f, r)]
        for r in range(8)
        for f in range(8)
        if board[r][f] is None
    ]


def legal_moves_for_piece(
    board: list[list[str | None]],
    square: str,
    color: str,
    en_passant_square: str | None = None,
) -> list[str]:
    """Legal (king-safe) target squares for the piece on ``square``."""
    symbol = piece_at(board, square)
    if symbol is None or _color_of(symbol) != color:
        return []
    targets = generate_piece_moves(board, square, color, en_passant_square)
    legal: list[str] = []
    for target in targets:
        new_board = _apply_move_on_board(board, square, target)
        if not is_king_in_check(new_board, color):
            legal.append(target)
    return sorted(targets)


def is_checkmate(board: list[list[str | None]], side_to_move: str) -> bool:
    """True if ``side_to_move`` is in checkmate."""
    if not is_king_in_check(board, side_to_move):
        return False
    return len(generate_candidates(board, side_to_move)) == 0


def is_stalemate(board: list[list[str | None]], side_to_move: str) -> bool:
    """True if ``side_to_move`` is in stalemate (no legal move, not in check)."""
    if is_king_in_check(board, side_to_move):
        return False
    return len(generate_candidates(board, side_to_move)) == 0


def is_terminal(board: list[list[str | None]], side_to_move: str) -> bool:
    """True if the position is checkmate or stalemate."""
    return is_checkmate(board, side_to_move) or is_stalemate(board, side_to_move)


def winner(board: list[list[str | None]], side_to_move: str) -> str | None:
    """Return the winning color if checkmate, else None."""
    if is_checkmate(board, side_to_move):
        return _opponent(side_to_move)
    return None


# ---------------------------------------------------------------------------
# Object record construction (for WorldState objects dict)
# ---------------------------------------------------------------------------


def reader_objects(board: list[list[str | None]]) -> list[Any]:
    """Build Object records from a board array."""
    from core.object import Object

    objects: list[Any] = []
    for rank in range(8):
        for file in range(8):
            symbol = board[rank][file]
            if symbol is None:
                continue
            square = INDEX_TO_SQUARE[_index(file, rank)]
            color = "white" if symbol.isupper() else "black"
            ptype = symbol.upper()
            obj = Object(
                id=f"{color}_{ptype}_{square}",
                class_name=f"{color}_{ptype}",
                class_type="object",
                agent_id=f"agent_{color}",
                domain_state={
                    "symbol": symbol,
                    "color": color,
                    "square": square,
                    "piece_type": ptype.lower(),
                    "has_moved": False,
                },
                signature={},
                signature_valid={},
                space={"position": [float(file), float(rank)]},
                kinematics=None,
                material=None,
                relations={},
                actions_allowed=["move"],
                salience=0.0,
                recognition_confidence=1.0,
                state="KNOWN",
                intentions=[],
                memory_links=[],
                constraints=[],
                attachments=[],
                metadata={},
                last_accessed=0.0,
            )
            objects.append(obj)
    return objects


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
    piece_value,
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


VALID_PIECE_SYMBOLS = set("pnbrqkPNBRQK")


def _parse_board_part(board_part: str) -> list[list[str | None]]:
    """Parse the piece-placement field of a FEN into an 8x8 array."""
    rows = board_part.split("/")
    if len(rows) != 8:
        raise ValueError(f"FEN board must have 8 ranks, got {len(rows)}")
    board: list[list[str | None]] = [[None] * 8 for _ in range(8)]
    for rank, row in enumerate(rows):
        file = 0
        for ch in row:
            if ch.isdigit():
                if ch == "0":
                    raise ValueError(f"invalid FEN digit 0 in rank {rank + 1}")
                file += int(ch)
                if file > 8:
                    raise ValueError(f"FEN rank {rank + 1} exceeds 8 files")
            elif ch in VALID_PIECE_SYMBOLS:
                if file >= 8:
                    raise ValueError(f"FEN rank {rank + 1} exceeds 8 files")
                board[rank][file] = ch
                file += 1
            else:
                raise ValueError(f"invalid FEN symbol {ch!r}")
        if file != 8:
            raise ValueError(f"FEN rank {rank + 1} has {file} files, expected 8")
    return board


def parse_fen(fen: str) -> dict[str, Any]:
    """Parse a (possibly full) FEN into board and metadata."""
    if not isinstance(fen, str) or not fen.strip():
        raise ValueError("FEN must be a non-empty string")
    parts = fen.strip().split()
    board = _parse_board_part(parts[0])

    side_to_move = "white"
    if len(parts) >= 2:
        if parts[1] not in ("w", "b"):
            raise ValueError(f"invalid FEN side-to-move field: {parts[1]!r}")
        side_to_move = "white" if parts[1] == "w" else "black"

    castling_rights = {
        "white_kingside": False,
        "white_queenside": False,
        "black_kingside": False,
        "black_queenside": False,
    }
    if len(parts) >= 3 and parts[2] != "-":
        castling_map = {
            "K": "white_kingside",
            "Q": "white_queenside",
            "k": "black_kingside",
            "q": "black_queenside",
        }
        for ch in parts[2]:
            if ch not in castling_map:
                raise ValueError(f"invalid FEN castling field: {parts[2]!r}")
            castling_rights[castling_map[ch]] = True

    en_passant_square = None
    if len(parts) >= 4 and parts[3] != "-":
        if parts[3] not in SQUARE_TO_INDEX:
            raise ValueError(f"invalid FEN en-passant square: {parts[3]!r}")
        en_passant_square = parts[3]

    halfmove_clock = 0
    if len(parts) >= 5:
        try:
            halfmove_clock = int(parts[4])
        except ValueError as exc:
            raise ValueError(f"invalid FEN halfmove clock: {parts[4]!r}") from exc
        if halfmove_clock < 0:
            raise ValueError("FEN halfmove clock must be >= 0")

    fullmove_number = 1
    if len(parts) >= 6:
        try:
            fullmove_number = int(parts[5])
        except ValueError as exc:
            raise ValueError(f"invalid FEN fullmove number: {parts[5]!r}") from exc
        if fullmove_number < 1:
            raise ValueError("FEN fullmove number must be >= 1")

    return {
        "board": board,
        "side_to_move": side_to_move,
        "castling_rights": castling_rights,
        "en_passant_square": en_passant_square,
        "halfmove_clock": halfmove_clock,
        "fullmove_number": fullmove_number,
    }


def board_from_fen(fen: str) -> list[list[str | None]]:
    """Parse a FEN position (board part) into an 8x8 array.

    Board convention: board[0] = chess rank 8, board[7] = chess rank 1.
    """
    if not isinstance(fen, str) or not fen.strip():
        raise ValueError("FEN must be a non-empty string")
    return _parse_board_part(fen.strip().split()[0])


def fen_from_state(
    board: list[list[str | None]],
    side_to_move: str = "white",
    castling_rights: dict[str, bool] | None = None,
    en_passant_square: str | None = None,
    halfmove_clock: int = 0,
    fullmove_number: int = 1,
) -> str:
    """Render a complete FEN from board and game metadata."""
    rights = castling_rights or {}
    castling = "".join(
        ch
        for ch, key in (
            ("K", "white_kingside"),
            ("Q", "white_queenside"),
            ("k", "black_kingside"),
            ("q", "black_queenside"),
        )
        if rights.get(key, False)
    ) or "-"
    side = "w" if side_to_move == "white" else "b"
    ep = en_passant_square or "-"
    return (
        f"{fen_from_board(board)} {side} {castling} {ep} "
        f"{int(halfmove_clock)} {int(fullmove_number)}"
    )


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
    if square not in SQUARE_TO_INDEX:
        return None
    idx = SQUARE_TO_INDEX[square]
    file, rank = _index_to_file_rank(idx)
    return board[rank][file]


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


def _en_passant_victim_square(
    board: list[list[str | None]],
    target: str,
    color: str,
    en_passant_square: str | None,
) -> str | None:
    """Return the square of the pawn capturable en passant, if any.

    The victim sits beside the moving pawn (behind ``target`` from the
    capturer's perspective) and must actually be an enemy pawn.
    """
    if not en_passant_square or target != en_passant_square:
        return None
    if target not in SQUARE_TO_INDEX:
        return None
    file, rank = _index_to_file_rank(SQUARE_TO_INDEX[target])
    victim_rank = rank + 1 if color == "white" else rank - 1
    if not _in_bounds(file, victim_rank):
        return None
    victim_square = INDEX_TO_SQUARE[_index(file, victim_rank)]
    victim = piece_at(board, victim_square)
    if (
        victim is not None
        and _color_of(victim) != color
        and _piece_type_of(victim) == "P"
    ):
        return victim_square
    return None


def captured_piece_for_move(
    board: list[list[str | None]],
    from_sq: str,
    to_sq: str,
    en_passant_square: str | None = None,
) -> str | None:
    """Return the enemy piece captured by a move before it is applied."""
    captured = piece_at(board, to_sq)
    if captured is not None:
        return captured
    symbol = piece_at(board, from_sq)
    if symbol is None or _piece_type_of(symbol) != "P":
        return None
    color = _color_of(symbol)
    if color is None:
        return None
    victim_square = _en_passant_victim_square(
        board, to_sq, color, en_passant_square
    )
    if victim_square is None:
        return None
    return piece_at(board, victim_square)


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
            elif (
                occupant is None
                and _en_passant_victim_square(
                    board, target, color, en_passant_square
                )
                is not None
            ):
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
    """True if ``by_color`` has any piece attacking ``square``.

    Attack semantics differ from move generation for pawns: pawns attack
    diagonally even when the target square is empty, and never attack straight
    ahead.
    """
    if square not in SQUARE_TO_INDEX:
        return False
    tf, tr = _index_to_file_rank(SQUARE_TO_INDEX[square])
    pawn_symbol = "P" if by_color == "white" else "p"
    # A white pawn attacks toward decreasing board rank; a black pawn toward
    # increasing board rank.
    attacker_rank = tr + 1 if by_color == "white" else tr - 1
    for af in (tf - 1, tf + 1):
        if _in_bounds(af, attacker_rank) and board[attacker_rank][af] == pawn_symbol:
            return True

    for df, dr in KNIGHT_MOVES:
        af, ar = tf + df, tr + dr
        if _in_bounds(af, ar):
            sym = board[ar][af]
            if (
                sym is not None
                and _color_of(sym) == by_color
                and _piece_type_of(sym) == "N"
            ):
                return True

    for df, dr in KING_MOVES:
        af, ar = tf + df, tr + dr
        if _in_bounds(af, ar):
            sym = board[ar][af]
            if (
                sym is not None
                and _color_of(sym) == by_color
                and _piece_type_of(sym) == "K"
            ):
                return True

    for directions, piece_types in (
        (ORTHOGONAL, ("R", "Q")),
        (DIAGONAL, ("B", "Q")),
    ):
        for df, dr in directions:
            f, r = tf + df, tr + dr
            while _in_bounds(f, r):
                sym = board[r][f]
                if sym is not None:
                    if (
                        _color_of(sym) == by_color
                        and _piece_type_of(sym) in piece_types
                    ):
                        return True
                    break
                f += df
                r += dr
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

    # En passant capture: remove the enemy pawn behind the target.
    ptype = _piece_type_of(symbol)
    color = _color_of(symbol)
    if (
        ptype == "P"
        and to_sq == en_passant_square
        and piece_at(board, to_sq) is None
        and color is not None
    ):
        victim_square = _en_passant_victim_square(
            board, to_sq, color, en_passant_square
        )
        if victim_square is not None:
            set_piece(new_board, victim_square, None)

    # Promotion.
    if promotion is not None and ptype == "P":
        to_file, to_rank = _index_to_file_rank(SQUARE_TO_INDEX[to_sq])
        if (color == "white" and to_rank == 0) or (color == "black" and to_rank == 7):
            promo = str(promotion).upper()
            if promo in ("Q", "R", "B", "N"):
                symbol = promo if color == "white" else promo.lower()

    set_piece(new_board, to_sq, symbol)

    # Castling: move the rook only when the rook belongs to the mover.
    if ptype == "K":
        from_file, from_rank = _index_to_file_rank(SQUARE_TO_INDEX[from_sq])
        to_file, _ = _index_to_file_rank(SQUARE_TO_INDEX[to_sq])
        if abs(to_file - from_file) == 2:  # castling
            if to_file > from_file:  # kingside
                rook_from = INDEX_TO_SQUARE[_index(7, from_rank)]
                rook_to = INDEX_TO_SQUARE[_index(5, from_rank)]
            else:  # queenside
                rook_from = INDEX_TO_SQUARE[_index(0, from_rank)]
                rook_to = INDEX_TO_SQUARE[_index(3, from_rank)]
            rook_symbol = piece_at(new_board, rook_from)
            if (
                rook_symbol is not None
                and _color_of(rook_symbol) == color
                and _piece_type_of(rook_symbol) == "R"
            ):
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
            for target in targets:
                # Kings are never captured: checkmate ends the game first.
                if _piece_type_of(piece_at(board, target)) == "K":
                    continue
                promotion = None
                if ptype == "P":
                    to_file, to_rank = _index_to_file_rank(SQUARE_TO_INDEX[target])
                    if (side_to_move == "white" and to_rank == 0) or (
                        side_to_move == "black" and to_rank == 7
                    ):
                        # Generate one candidate per promotion choice.
                        for promo in PROMOTION_PIECES:
                            promo_label = (
                                promo.upper()
                                if side_to_move == "white"
                                else promo
                            )
                            pseudo_legal.append(
                                {
                                    "action_id": f"move({square} -> {target}={promo_label})",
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
    king_sq = find_king(board, side_to_move)
    home_rank = 7 if side_to_move == "white" else 0
    if king_sq is not None and not is_king_in_check(board, side_to_move):
        k_file, k_rank = _index_to_file_rank(SQUARE_TO_INDEX[king_sq])
        if k_file == 4 and k_rank == home_rank:
            # Kingside castling.
            if castling_rights.get(f"{side_to_move}_kingside", False):
                rook_sq = INDEX_TO_SQUARE[_index(7, k_rank)]
                rook_sym = piece_at(board, rook_sq)
                if (
                    rook_sym is not None
                    and _color_of(rook_sym) == side_to_move
                    and _piece_type_of(rook_sym) == "R"
                ):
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
                rook_sym = piece_at(board, rook_sq)
                if (
                    rook_sym is not None
                    and _color_of(rook_sym) == side_to_move
                    and _piece_type_of(rook_sym) == "R"
                ):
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
        if _piece_type_of(piece_at(board, target)) == "K":
            continue
        new_board = _apply_move_on_board(
            board, square, target, None, en_passant_square
        )
        if not is_king_in_check(new_board, color):
            legal.append(target)
    return sorted(legal)


def is_checkmate(
    board: list[list[str | None]],
    side_to_move: str,
    en_passant_square: str | None = None,
    castling_rights: dict[str, bool] | None = None,
) -> bool:
    """True if ``side_to_move`` is in checkmate."""
    if not is_king_in_check(board, side_to_move):
        return False
    return (
        len(
            generate_candidates(
                board, side_to_move, en_passant_square, castling_rights
            )
        )
        == 0
    )


def is_stalemate(
    board: list[list[str | None]],
    side_to_move: str,
    en_passant_square: str | None = None,
    castling_rights: dict[str, bool] | None = None,
) -> bool:
    """True if ``side_to_move`` is in stalemate (no legal move, not in check)."""
    if is_king_in_check(board, side_to_move):
        return False
    return (
        len(
            generate_candidates(
                board, side_to_move, en_passant_square, castling_rights
            )
        )
        == 0
    )


def is_insufficient_material(board: list[list[str | None]]) -> bool:
    """True if neither side can checkmate by any legal sequence.

    Covers K vs K, K + one minor vs K, and positions with only bishops where
    every bishop is confined to the same color complex.
    """
    non_kings: list[tuple[str, int, int]] = []
    bishop_colors: set[int] = set()
    for rank in range(8):
        for file in range(8):
            symbol = board[rank][file]
            if symbol is None:
                continue
            ptype = symbol.upper()
            if ptype == "K":
                continue
            if ptype in ("P", "R", "Q"):
                return False
            non_kings.append((ptype, file, rank))
            if ptype == "B":
                bishop_colors.add((file + rank) % 2)
    if not non_kings:
        return True
    if len(non_kings) == 1:
        return True
    # Only bishops (or only bishops plus same-color bishops) can never mate.
    if all(ptype == "B" for ptype, _, _ in non_kings):
        return len(bishop_colors) <= 1
    return False


def is_fifty_move_draw(halfmove_clock: int) -> bool:
    """True when the halfmove clock reaches the 50-move (100 ply) rule."""
    try:
        return int(halfmove_clock) >= 100
    except (TypeError, ValueError):
        return False


def is_terminal(
    board: list[list[str | None]],
    side_to_move: str,
    en_passant_square: str | None = None,
    castling_rights: dict[str, bool] | None = None,
    halfmove_clock: int = 0,
) -> bool:
    """True if checkmate, stalemate, insufficient material, or 50-move draw."""
    if is_insufficient_material(board) or is_fifty_move_draw(halfmove_clock):
        return True
    return is_checkmate(
        board, side_to_move, en_passant_square, castling_rights
    ) or is_stalemate(board, side_to_move, en_passant_square, castling_rights)


def winner(
    board: list[list[str | None]],
    side_to_move: str,
    en_passant_square: str | None = None,
    castling_rights: dict[str, bool] | None = None,
) -> str | None:
    """Return the winning color if checkmate, else None."""
    if is_checkmate(board, side_to_move, en_passant_square, castling_rights):
        return _opponent(side_to_move)
    return None


ROOK_HOME_SQUARES: dict[str, tuple[str, str]] = {
    "a1": ("white", "queenside"),
    "h1": ("white", "kingside"),
    "a8": ("black", "queenside"),
    "h8": ("black", "kingside"),
}


def apply_candidate(world: Any, candidate: dict[str, Any]) -> None:
    """Apply a chess move to a WorldState/Thought Copy (mutates the copy)."""
    if world.context is None:
        world.context = {}
    ctx = world.context
    board = ctx.get("board")
    if board is None:
        return
    from_sq = candidate["from_square"]
    to_sq = candidate["to_square"]
    promotion = candidate.get("promotion")
    ep = ctx.get("en_passant_square")

    moved_symbol = piece_at(board, from_sq)
    if moved_symbol is None:
        raise ValueError(f"no piece to move on {from_sq!r}")
    moved_color = _color_of(moved_symbol)
    if moved_color is None:
        raise ValueError(f"invalid piece on {from_sq!r}")
    moved_type = _piece_type_of(moved_symbol)
    captured_piece = captured_piece_for_move(board, from_sq, to_sq, ep)

    new_board = _apply_move_on_board(
        board, from_sq, to_sq, promotion, ep
    )

    # En passant target exists only immediately after a two-square pawn push.
    new_ep: str | None = None
    from_file, from_rank = _index_to_file_rank(SQUARE_TO_INDEX[from_sq])
    to_file, to_rank = _index_to_file_rank(SQUARE_TO_INDEX[to_sq])
    if moved_type == "P" and from_file == to_file and abs(to_rank - from_rank) == 2:
        new_ep = INDEX_TO_SQUARE[
            _index(to_file, (from_rank + to_rank) // 2)
        ]

    # Update castling rights for king/rook moves and any capture on a rook
    # home square (including capturing the rook itself).
    new_cr = dict(ctx.get("castling_rights") or {})
    if moved_type == "K":
        new_cr[f"{moved_color}_kingside"] = False
        new_cr[f"{moved_color}_queenside"] = False
    elif moved_type == "R" and from_sq in ROOK_HOME_SQUARES:
        side, wing = ROOK_HOME_SQUARES[from_sq]
        new_cr[f"{side}_{wing}"] = False
    if to_sq in ROOK_HOME_SQUARES:
        side, wing = ROOK_HOME_SQUARES[to_sq]
        new_cr[f"{side}_{wing}"] = False

    # Halfmove clock resets on pawn moves and captures, otherwise increments.
    halfmove_clock = int(ctx.get("halfmove_clock", 0) or 0)
    if moved_type == "P" or captured_piece is not None:
        halfmove_clock = 0
    else:
        halfmove_clock += 1

    new_side = _opponent(moved_color)
    fullmove_number = int(ctx.get("fullmove_number", 1) or 1)
    if new_side == "white":
        fullmove_number += 1

    ctx["board"] = new_board
    ctx["side_to_move"] = new_side
    ctx["en_passant_square"] = new_ep
    ctx["castling_rights"] = new_cr
    ctx["halfmove_clock"] = halfmove_clock
    ctx["fullmove_number"] = fullmove_number
    ctx["fen"] = fen_from_state(
        new_board,
        side_to_move=new_side,
        castling_rights=new_cr,
        en_passant_square=new_ep,
        halfmove_clock=halfmove_clock,
        fullmove_number=fullmove_number,
    )
    ctx["last_move"] = {
        "from_square": from_sq,
        "to_square": to_sq,
        "promotion": promotion,
        "color": moved_color,
    }

    # Preserve per-color capture info so an opponent reply during projection
    # cannot overwrite our own candidate's capture record.
    capture_by_color = dict(ctx.get("captured_piece_by_color") or {})
    capture_by_color[moved_color] = captured_piece
    ctx["captured_piece_by_color"] = capture_by_color
    ctx["captured_piece"] = captured_piece

    # Track board+turn keys to detect and discourage repetition loops.
    pos_key = f"{fen_from_board(new_board)} {new_side}"
    history = list(ctx.get("position_history") or [])
    history.append(pos_key)
    if len(history) > 32:
        history = history[-32:]
    ctx["position_history"] = history
    pos_by_color = dict(ctx.get("last_position_key_by_color") or {})
    pos_by_color[moved_color] = pos_key
    ctx["last_position_key_by_color"] = pos_by_color

    world.objects = {obj.id: obj for obj in reader_objects(new_board)}


# ---------------------------------------------------------------------------
# Object record construction (for WorldState objects dict)
# ---------------------------------------------------------------------------


def reader_objects(board: list[list[str | None]]) -> list[Any]:
    """Build Object records from a board array with spatial and threat cues."""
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
            under_attack = is_square_attacked(board, square, _opponent(color))
            threat_level = 1.0 if (ptype == "K" and under_attack) else (0.8 if under_attack else 0.0)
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
                    "position": [float(file), float(rank)],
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
                metadata={"critical": ptype == "K", "threat_level": threat_level},
                threat_level=threat_level,
                last_accessed=0.0,
            )
            objects.append(obj)
    return objects


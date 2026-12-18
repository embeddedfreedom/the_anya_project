# 05 — Chess Example

A complete walkthrough of ANYA's chess domain. All code referenced here ships
on this branch (`hardening`, under `domains/chess/`). No AI is involved —
just deterministic move generation, Thought Copy projection, and constraint
evaluation.

Assumes you have read `01_introduction.md` and `02_architecture.md`.

## What chess looks like in ANYA

ANYA plays chess by:

1. **Reading** a FEN string into piece objects (Block 1 reader).
2. **Recognizing** each piece against the Object Book (Block 2 — symbolic
   match on `class_name`, e.g. `white_pawn`, `black_king`).
3. **Generating** all legal candidate moves (piece geometry + king safety).
4. **Projecting** each move on a Thought Copy: my move → opponent's reply →
   evaluate the resulting position (Block 3 + Block 4).
5. **Scoring** with constraints: king safety (hard), material balance,
   check given, piece safety (soft).
6. **Choosing** the best feasible candidate and emitting a DecisionTrace.

No alpha-beta, no transposition tables, no opening book, no neural eval.

## Domain profile (`domains/chess/config.py`)

`ChessProfile(DomainProfile)`:

| Field | Value |
|-------|-------|
| `name` | `"chess"` |
| `state_space` | `"grid"` |
| `time_kind` | `"discrete"` |
| `action_schemas` | `move` (primitive `"move"`; params: `from_square`, `to_square`, `promotion`) |
| `modes` | `{"normal": ...}` (single mode) |
| `constraints` | `c_king_safety`, `c_no_king_capture` (hard); `c_check_given`, `c_material`, `c_piece_safety` (soft) |
| `fail_safe` | `"game_over"` |
| `configuration` | `unknown_policy: strict`, `budget_ms: 1000`, `abandonment_threshold: 0.8` |

Hooks implemented: `make_book`, `make_world`, `generate_candidates`,
`apply_candidate`, `evaluate_candidate`, `find_at_risk`, `fallback_modes`,
`invoke_fail_safe`, `active_agent_ids`, `predict_agent_action`,
`is_terminal`, `constraint_is_hard`, `conflict_is_hard`,
`goal_deadline_exceeded`.

## Objects (`domains/chess/objects.py`)

Piece definitions with symbols, colors, and material values:

| Piece | Symbol | Color | Value |
|-------|--------|-------|-------|
| pawn | P / p | white / black | 100 |
| knight | N / n | white / black | 320 |
| bishop | B / b | white / black | 330 |
| rook | R / r | white / black | 500 |
| queen | Q / q | white / black | 900 |
| king | K / k | white / black | 0 (king safety is a hard constraint) |

`STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"`.

`DEFAULT_BOARD` is the 8×8 array (rank 8 first, file a first), `None` = empty.

Square naming: `SQUARE_NAMES` (a1..h8), `SQUARE_TO_INDEX` / `INDEX_TO_SQUARE`
maps. Direction vectors: `ORTHOGONAL`, `DIAGONAL`, `KNIGHT_MOVES`, `KING_MOVES`,
`PAWN_FORWARD`, `PAWN_CAPTURE`.

`CHESS_PIECES` maps each piece name to `{"symbol", "color", "value"}`.

## Reader (`domains/chess/reader.py`)

`ChessReader` parses a FEN string into one `Object` per piece. Each piece
object has `class_name` like `"white_pawn"` or `"black_king"`,
`domain_state = {"symbol": ..., "color": ..., "square": ..., ...}`, and
`recognition_confidence = 1.0`.

The Object Book recognizes them by exact `class_name` match (symbolic path,
confidence 1.0). No signatures needed for chess.

## Actions (`domains/chess/actions.py`)

`SUPPORTED_ACTIONS = ["move"]`.

Move generation (deterministic, geometric):

1. Enumerate every piece of the side to move.
2. Generate candidate target squares by the piece's movement pattern.
3. Sliding pieces (rook, bishop, queen) stop at the first occupied square;
   captures allowed on the first enemy piece, then stop.
4. Knights jump; kings step one square in any direction.
5. Pawns move forward one (or two from starting rank), capture diagonally,
   support en passant, and promote on the last rank.
6. Prune any move that leaves the own king in check (temporal legality).
7. Prune any move that captures own pieces (hard constraint).

Castling and en passant are included as special move types. Ordering is
deterministic (by square name). No random sampling.

Each candidate: `action_id`, `action = "move"`, `agent_id`,
`parameters = {from_square, to_square, promotion?}`.

`apply_candidate` mutates a Thought Copy only: updates the board array,
context (`side_to_move`, `en_passant_square`, `castling_rights`), halfmove /
fullmove clocks.

Helpers: `is_square_attacked`, `is_king_in_check`, `is_checkmate`,
`is_stalemate`, `is_terminal`, `legal_moves_for_piece`, `empty_squares`,
`reader_objects`, `winner`, `piece_at`, `board_from_fen`.

## Constraints (`domains/chess/constraints.py`)

`CONSTRAINTS`:

| ID | Category | Hard? | Weight | Meaning |
|----|----------|-------|--------|---------|
| `c_king_safety` | king_safety | yes | 1.0 | own king must not be capturable after the move |
| `c_no_king_capture` | legality | yes | 1.0 | may not capture the opposing king |
| `c_check_given` | tempo | no | 0.4 | giving check reduces cost |
| `c_material` | material | no | 0.3 | capturing material reduces cost; losing material increases it |
| `c_piece_safety` | safety | no | 0.3 | moving to a capturable square increases cost |

Legality (piece movement, no own-piece capture) is enforced by
`generate_candidates` before projection, so it is not re-checked here.

`evaluate_candidate(projected, candidate, mode)` checks the projected board
(context holds `board`, `side_to_move`) and returns
`{feasible, hard_violations, soft_violations, total_violation, cost,
cost_breakdown}`.

## Modes (`domains/chess/modes.py`)

Chess is single-mode: `normal`. `allowed_transitions = []`. If no legal move
exists, the fail-safe (`game_over`) is invoked.

`fallback_modes(current_mode)` returns `[current_mode]`.

## Fail-safe (`domains/chess/fail_safe.py`)

`game_over(world)` evaluates the terminal position:

- checkmate → opponent wins
- stalemate → draw
- no legal move → game over

Returns a dict: `{invoked, hook, reason, result, winner?, message}`.

## A worked example: white to move from the starting position

FEN: `rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1`

1. Reader creates 32 piece objects. Object Book matches each by `class_name`.
2. Working memory admits the white pieces (side to move) plus the black king
   (goal-relevant).
3. `generate_candidates` produces all legal white opening moves:
   `e2-e4`, `d2-d4`, `Nb1-c3`, `Ng1-f3`, `c2-c4`, etc. (20 legal first moves).
4. For each candidate, project on a Thought Copy:
   - apply white's move
   - predict black's reply via `predict_agent_action` (most frequent response
     in memory, or a domain fallback)
   - project black's reply
5. Evaluate constraints: king safety (hard) filters out any move leaving the
   white king in check; material and piece safety add soft cost.
6. Select the best feasible candidate by
   `(feasible, total_violation, cost, action_id)`.
7. Emit a `DecisionTrace` with the selected move and reasoning.

## Trace example (abbreviated)

```
DecisionTrace trace_chess_0  domain=chess  mode=normal
Goal: checkmate the opponent
Candidates in normal mode:
  move(e2-e4)            FEASIBLE  ok          cost=0.120
  move(d2-d4)            FEASIBLE  ok          cost=0.150
  move(Nb1-c3)           FEASIBLE  ok          cost=0.180
  ...
SELECTED: move(e2-e4)  (mode=normal)
  reason: lowest cost among feasible candidates
Final mode: normal
```

## Branch note

The chess implementation is fully present on `hardening` under
`domains/chess/`. Its tests live on the `chess` branch
(`tests/domains/test_chess.py`, committed as part of `fca42de`). To run them,
checkout the `chess` branch:

```bash
git checkout chess
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest tests.domains.test_chess -v
git checkout hardening
```

No maze or terrain code is imported onto `hardening`; those examples live on
their own branches (`maze`, `terrain`) and are documented separately
(`06_maze_example.md`, `07_terrain_example.md`).

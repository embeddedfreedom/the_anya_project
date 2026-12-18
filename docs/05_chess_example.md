<!--
  Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
  This program is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.
-->
# 05 — Chess Example

A complete walkthrough of ANYA's chess domain. All code referenced here ships
on `master` under `domains/chess/`. No AI is involved —
just deterministic move generation, Thought Copy projection, and constraint
evaluation.

**Domain maturity:** This is a **reference implementation** proving that ANYA's
core is domain-neutral. It is **not a hardened chess engine** — it demonstrates
the framework's ability to model a turn-based board game, not production-grade
chess play.

Assumes you have read `01_introduction.md` and `02_architecture.md`.

## What chess looks like in ANYA

ANYA plays chess by:

1. **Reading** a FEN string into piece objects (Block 1 reader).
2. **Recognizing** each piece against the Object Book (Block 2 — symbolic
   match on `class_name`, e.g. `white_P`, `black_K`).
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
| `constraints` | `c_king_safety`, `c_no_king_capture` (hard); `c_check_given`, `c_material`, `c_piece_safety`, `c_center_control`, `c_development` (soft) |
| `fail_safe` | `"game_over"` |
| `configuration` | `unknown_policy: strict`, `budget_ms: 1000`, `abandonment_threshold: 0.8`, `salience_weights: {proximity: 0.0, relevance: 0.4, novelty: 0.1, threat: 0.5}` |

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
maps, and helpers `square_to_index`, `index_to_square`, `square_color`,
`piece_value`. Direction vectors: `ORTHOGONAL`, `DIAGONAL`, `KNIGHT_MOVES`,
`KING_MOVES`, `PAWN_FORWARD`, `PAWN_CAPTURE`.

`CHESS_PIECES` maps each piece name to `{"symbol", "color", "value"}`.

## Reader (`domains/chess/reader.py`)

`ChessReader` parses a FEN string (via `reader_objects(board)`) into one `Object`
per piece. Each piece object has `class_name` like `"white_P"` or `"black_K"`,
`domain_state = {"symbol": ..., "color": ..., "square": ..., "piece_type": ..., "has_moved": False, "position": [file, rank]}`,
`space = {"position": [file, rank]}`, `metadata = {"critical": ptype == "K", "threat_level": ...}` (`1.0` for checked king, `0.8` for attacked piece, `0.0` otherwise),
and `recognition_confidence = 1.0`.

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
fullmove clocks, `captured_piece_by_color`, `position_history`, and
`last_position_key_by_color`.

Helpers: `parse_fen`, `board_from_fen`, `fen_from_state`, `fen_from_board`,
`is_square_attacked`, `is_king_in_check`, `is_checkmate`, `is_stalemate`,
`is_insufficient_material`, `is_fifty_move_draw`, `is_terminal`,
`legal_moves_for_piece`, `captured_piece_for_move`, `empty_squares`,
`reader_objects`, `winner`, `piece_at`.

## Constraints (`domains/chess/constraints.py`)

`CONSTRAINTS`:

| ID | Category | Hard? | Weight | Meaning |
|----|----------|-------|--------|---------|
| `c_king_safety` | king_safety | yes | 1.0 | own king must not be left in check after the move |
| `c_no_king_capture` | legality | yes | 1.0 | may not capture the opposing king |
| `c_check_given` | tempo | no | 1.0 | putting the opponent in check reduces cost |
| `c_material` | material | no | 1.0 | capturing material reduces cost; losing material increases it |
| `c_piece_safety` | safety | no | 1.0 | moving to a square the opponent can capture next reply is risky |
| `c_center_control` | positional | no | 0.5 | occupying or attacking central squares is good |
| `c_development` | positional | no | 0.5 | moving pieces from the back rank is good |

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
- insufficient material / fifty-move rule → draw
- no legal move → game over

Returns a dict: `{invoked, hook, reason, result, winner?, message}`.

## A worked example: white to move from the starting position

FEN: `rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1`

1. Reader creates 32 piece objects. Object Book matches each by `class_name`.
2. Working memory pins both kings (`critical=True`) and admits threatened
   pieces (`threat_level`) using `salience_weights`.
3. `generate_candidates` produces all legal white opening moves:
   `e2-e4`, `d2-d4`, `Nb1-c3`, `Ng1-f3`, `c2-c4`, etc. (20 legal first moves).
4. For each candidate, project on a Thought Copy:
   - apply white's move
   - predict black's reply via `predict_agent_action` (deterministically ranks
     checkmate first, then winning/equal captures, safe checks, and safe quiet
     moves, avoiding hanging pieces)
   - project black's reply
5. Evaluate constraints: king safety rejects step-1 self-checks, penalizes
   opponent check/mate threats after step 2, and scores material, piece
   safety, center control, development, and repetition avoidance.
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

## Tests & domain notes

The chess implementation (`domains/chess/`) and its regression test suite
(`tests/domains/test_chess.py`) both live on `master`. To run the chess tests:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest tests.domains.test_chess -v
```

Maze and terrain examples are also on `master` and documented in
`06_maze_example.md` and `07_terrain_example.md`.

---

## Deep dive: `domains/chess/objects.py`

### Piece definitions

| Piece | Symbol | Color | Value | class_name |
|-------|--------|-------|-------|------------|
| White pawn | P | white | 100 | `white_P` |
| White knight | N | white | 320 | `white_N` |
| White bishop | B | white | 330 | `white_B` |
| White rook | R | white | 500 | `white_R` |
| White queen | Q | white | 900 | `white_Q` |
| White king | K | white | 0 | `white_K` |
| Black pawn | p | black | 100 | `black_P` |
| Black knight | n | black | 320 | `black_N` |
| Black bishop | b | black | 330 | `black_B` |
| Black rook | r | black | 500 | `black_R` |
| Black queen | q | black | 900 | `black_Q` |
| Black king | k | black | 0 | `black_K` |

The king's value is 0 because king safety is enforced by a hard constraint
(`c_king_safety`), not by material value.

### `CHESS_PIECES` dict

```python
CHESS_PIECES: dict[str, dict[str, Any]] = {
    "white_pawn": {"symbol": "P", "color": "white", "value": 100},
    "white_knight": {"symbol": "N", "color": "white", "value": 320},
    "white_bishop": {"symbol": "B", "color": "white", "value": 330},
    "white_rook": {"symbol": "R", "color": "white", "value": 500},
    "white_queen": {"symbol": "Q", "color": "white", "value": 900},
    "white_king": {"symbol": "K", "color": "white", "value": 0},
    "black_pawn": {"symbol": "p", "color": "black", "value": 100},
    "black_knight": {"symbol": "n", "color": "black", "value": 320},
    "black_bishop": {"symbol": "b", "color": "black", "value": 330},
    "black_rook": {"symbol": "r", "color": "black", "value": 500},
    "black_queen": {"symbol": "q", "color": "black", "value": 900},
    "black_king": {"symbol": "k", "color": "black", "value": 0},
}
```

### Direction vectors

```python
ORTHOGONAL = [(1, 0), (-1, 0), (0, 1), (0, -1)]
DIAGONAL = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
ALL_DIRECTIONS = ORTHOGONAL + DIAGONAL
KNIGHT_MOVES = [(1, 2), (1, -2), (-1, 2), (-1, -2),
                (2, 1), (2, -1), (-2, 1), (-2, -1)]
KING_MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1),
              (1, 1), (1, -1), (-1, 1), (-1, -1)]
PAWN_FORWARD = {"white": (0, -1), "black": (0, 1)}
PAWN_CAPTURE = {"white": [(1, -1), (-1, -1)],
                "black": [(1, 1), (-1, 1)]}
```

### Square naming

```python
SQUARE_NAMES: list[str] = []  # a1, b1, ..., h8 (64 entries)
SQUARE_TO_INDEX: dict[str, int] = {sq: i for i, sq in enumerate(SQUARE_NAMES)}
INDEX_TO_SQUARE: dict[int, str] = {i: sq for i, sq in enumerate(SQUARE_NAMES)}
```

Note: `SQUARE_NAMES` is ordered rank 8 first (a8, b8, ... h8), then rank 7,
etc. down to rank 1. So `SQUARE_TO_INDEX["a1"]` = 56 (last rank, first file),
and `SQUARE_TO_INDEX["h8"]` = 7 (first rank, last file).

Wait — actually let me check. Looking at the source:
```python
for rank in range(7, -1, -1):          # 8 -> 1
    for file in range(8):              # a -> h
        SQUARE_NAMES.append(f"{chr(ord('a') + file)}{rank + 1}")
```

So rank 8 comes first: a8=0, b8=1, ... h8=7, a7=8, ... h7=15, ... a1=56, ... h1=63.
`square_to_index("e4")` = index of rank 4, file e = (8-4)*8 + 4 = 4*8+4 = 36.

### `STARTING_FEN`

```
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
```

- `rnbqkbnr` — black back rank (rank 8)
- `pppppppp` — black pawns (rank 7)
- `8` × 4 — empty ranks 6, 5, 4, 3
- `PPPPPPPP` — white pawns (rank 2)
- `RNBQKBNR` — white back rank (rank 1)
- `w` — white to move
- `KQkq` — all castling rights available
- `-` — no en passant target
- `0` — halfmove clock
- `1` — fullmove number

### `DEFAULT_BOARD`

8×8 array, rank 8 first, file a first. `None` = empty, piece symbols = occupied.

---

## Deep dive: `domains/chess/reader.py`

### `ChessReader` class

```python
class ChessReader(PerceptionPlugin):
    name = "chess_reader"
    version = "1.0"
    modalities = ["fen", "array"]
    supported_domains = ["chess"]

    def read(self, raw_input: Any, context: dict[str, Any]) -> PerceptionResult:
```

#### FEN parsing algorithm

1. Split FEN by spaces into 6 fields: board, side, castling, en_passant,
   halfmove, fullmove.
2. Parse the board field: iterate over ranks (8 to 1), expand digits to
   empty squares, create one `Object` per piece.
3. Each piece object gets:
   - `id`: `f"{color}_{ptype}_{square}"` (e.g. `"black_R_a8"`)
   - `class_name`: `f"{color}_{ptype}"` (e.g. `"white_P"`, `"black_K"`)
   - `class_type`: `"object"`
   - `domain_state`: `{"symbol": ..., "color": ..., "square": ..., "piece_type": ..., "has_moved": False, "position": [file, rank]}`
   - `actions_allowed`: `["move"]`
   - `recognition_confidence`: `1.0`
   - `state`: `"KNOWN"`

#### Return value

`PerceptionResult(frame_id="chess_frame", timestamp=..., objects=[32 objects],
degraded=False, errors=[])`

---

## Deep dive: `domains/chess/actions.py`

### Move generation algorithm (deterministic, geometric)

```
FOR each piece of side to move:
    FOR each target square by piece's movement pattern:
        IF sliding piece (rook, bishop, queen):
            STOP at first occupied square
            ALLOW capture on first enemy piece, then stop
        IF knight: jump (no blocking)
        IF king: step one square in any direction
        IF pawn:
            move forward one (or two from starting rank)
            capture diagonally
            support en passant
            promote on last rank
        PRUNE: move that leaves own king in check (temporal legality)
        PRUNE: move that captures own pieces (hard constraint)
```

### Special move types

| Move type | Description |
|-----------|-------------|
| Quiet move | Piece moves to empty square |
| Capture | Piece captures enemy piece |
| En passant | Pawn captures pawn that just moved two squares |
| Castling kingside | King moves two squares toward rook, rook jumps |
| Castling queenside | King moves two squares toward rook, rook jumps |
| Promotion | Pawn reaches last rank, promotes to Q/R/B/N |

### Candidate dict structure

```python
{
    "action_id": "move(e2-e4)",           # or "move(e7-e8q)" for promotion
    "action": "move",
    "agent_id": "agent_white",             # or "agent_black"
    "parameters": {
        "from_square": "e2",
        "to_square": "e4",
        "promotion": "q"                   # only for pawn promotion
    }
}
```

### `apply_candidate` algorithm

1. Read `from_square`, `to_square`, `promotion` from `candidate["parameters"]`.
2. Capture the piece at `to_square` (if any) before applying.
3. Apply the move on the board array.
4. Update en passant target (set only if pawn moved two squares).
5. Update castling rights (if king or rook moved).
6. Switch `side_to_move`.
7. Increment halfmove clock (reset to 0 on capture or pawn move).
8. Increment fullmove number after black's move.
9. Update board array in `context["board"]`.

**Key guarantee:** `apply_candidate` mutates a Thought Copy only. The real
world's board is never changed.

### Helper functions

| Function | Purpose |
|----------|---------|
| `piece_at(board, square)` | Get piece symbol at a square |
| `_color_of(symbol)` | Get color ("white"/"black") of a piece |
| `_piece_type_of(symbol)` | Get piece type ("P", "N", etc.) |
| `is_square_attacked(board, square, attacker_color)` | Is square attacked by color? |
| `is_king_in_check(board, king_color)` | Is king in check? |
| `is_checkmate(board, side_to_move)` | Is side checkmated? |
| `is_stalemate(board, side_to_move)` | Is side stalemated? |
| `is_terminal(board)` | Is game over (checkmate or stalemate)? |
| `winner(board, side_to_move)` | Who wins if checkmated? |
| `legal_moves_for_piece(board, square, side, ep, cr)` | Legal moves for one piece |
| `generate_candidates(board, side, ep, cr)` | All legal candidates for side |
| `empty_squares(board)` | List of empty squares |
| `reader_objects(fen)` | Convert FEN to Object list |
| `board_from_fen(fen)` | Parse FEN into board array |

---

## Deep dive: `domains/chess/config.py`

### `ChessProfile` class hierarchy

```
DomainProfile (core/profile.py)
└── ChessProfile (domains/chess/config.py)
    ├── make_book() → ObjectBook
    ├── make_world(fen, side_to_move, ...) → WorldState
    ├── generate_candidates(world, agent_id) → list[dict]
    ├── apply_candidate(world, candidate) → None
    ├── evaluate_candidate(projected, candidate, mode) → dict
    ├── find_at_risk(world) → str | None
    ├── fallback_modes(current_mode) → list[str]
    ├── invoke_fail_safe(world) → dict
    ├── active_agent_ids(world) → list[str]
    ├── predict_agent_action(world, agent_id) → dict | None
    ├── is_terminal(world) → bool
    ├── constraint_is_hard(constraint, mode) → bool
    ├── conflict_is_hard(event, mode) → bool
    └── goal_deadline_exceeded(goal, candidate) → bool
```

### `make_book()` — Object Book with 32 piece concepts

```python
def make_book() -> ObjectBook:
    concepts = []
    for name, data in CHESS_PIECES.items():
        concepts.append(Concept(
            name=name,
            version=1,
            status="active",
            source="human_taught",
            class_type="object",
            signature_templates={},       # Chess uses symbolic, not signatures
            signature_valid={},
            signature_weights={},
            distance_threshold=0.3,
            min_confidence=0.5,
            properties={
                "symbol": data["symbol"],
                "color": data["color"],
                "value": data["value"],
            },
            allowed_actions=["move"],
            human_rule=None,
            recognizer_spec=None,
        ))
    return ObjectBook(concepts)
```

### `make_world()` — WorldState from FEN

```python
def make_world(fen=STARTING_FEN, side_to_move="white", halfmove_clock=0,
               fullmove_number=1, en_passant_square=None,
               castling_rights=None) -> WorldState:
```

1. `ChessReader().read(fen, {})` → 32 piece objects.
2. Parse FEN fields into `context`:
   - `fen`, `side_to_move`, `halfmove_clock`, `fullmove_number`
   - `en_passant_square`, `castling_rights`, `reader_errors`, `board`
3. Create `Goal(id="goal_checkmate", description="checkmate the opponent",
   success_condition="opponent has no legal move and is in check")`.
4. Set `constraints=list(CONSTRAINTS)`.
5. Return `WorldState(world_id="chess_0", domain="chess", time_model="discrete",
   mode="normal", objects=objects, context=context, goals=[goal],
   constraints=constraints)`.

### `ChessProfile.__init__()` — all fields

```python
super().__init__(
    name="chess",
    state_schema={"fields": ["symbol", "color", "square", "piece_type", "has_moved"]},
    state_space="grid",
    time_kind="discrete",
    signature_channels={},           # No visual signatures for chess
    relation_vocabulary={},          # No derived relations for chess
    action_schemas=[ActionSchema(
        name="move", primitive="move",
        parameters={"from_square": "Square", "to_square": "Square",
                    "promotion": "PieceType"},
        supported_domains=["chess"],
    )],
    conflict_rules=[],               # Chess uses move-gen pruning, not conflict rules
    policy_features={},
    teacher_predicates={},
    modes=dict(MODES),               # {"normal": Mode(...)}
    constraints=list(CONSTRAINTS),   # 5 constraints (2 hard, 3 soft)
    constraint_precedence=["legality", "king_safety", "material", "safety"],
    fail_safe="game_over",
    configuration={
        "unknown_policy": "strict",
        "budget_ms": 1000,
        "abandonment_threshold": 0.8,
        "salience_weights": {
            "proximity": 0.0,
            "relevance": 0.4,
            "novelty": 0.1,
            "threat": 0.5,
        },
    },
)
```

### Hook implementations

| Hook | Implementation |
|------|---------------|
| `make_book()` | Returns `make_book()` |
| `make_world()` | Returns `make_world()` with all FEN parameters |
| `generate_candidates(world, agent_id)` | Calls `generate_candidates(board, side, ep, cr)` |
| `apply_candidate(world, candidate)` | Updates board, castling, en passant, clocks |
| `evaluate_candidate(projected, candidate, mode)` | Calls `evaluate_candidate(projected, candidate, mode)` |
| `find_at_risk(world)` | Finds a piece under attack by opponent |
| `fallback_modes(current_mode)` | Returns `[current_mode]` (single mode) |
| `invoke_fail_safe(world)` | Returns `game_over(world)` |
| `active_agent_ids(world)` | Returns `["agent_white"]` or `["agent_black"]` |
| `predict_agent_action(world, agent_id)` | Ranks replies by `(mate_flag, tier, net_capture, capture_value, check_flag)` |
| `is_terminal(world)` | Checks checkmate, stalemate, insufficient material, and fifty-move rule |
| `constraint_is_hard(constraint, mode)` | Returns `constraint.hard` |
| `conflict_is_hard(event, mode)` | Returns `severity == "hard"` |
| `goal_deadline_exceeded(goal, candidate)` | Returns `False` (chess has no deadlines) |

### `PROFILE = ChessProfile()`

Module-level singleton instance used by the engine and tests.

---

## Deep dive: `domains/chess/constraints.py`

### `CONSTRAINTS` list (7 constraints)

```python
CONSTRAINTS = [
    Constraint(
        id="c_king_safety",
        category="king_safety",
        weight=1.0,
        hard=True,
        source="domain",
        description="the own king must not be left in check after the move",
    ),
    Constraint(
        id="c_no_king_capture",
        category="legality",
        weight=1.0,
        hard=True,
        source="domain",
        description="may not capture the opposing king (game ends by checkmate)",
    ),
    Constraint(
        id="c_check_given",
        category="tempo",
        weight=1.0,
        hard=False,
        source="domain",
        description="putting the opponent in check reduces cost",
    ),
    Constraint(
        id="c_material",
        category="material",
        weight=1.0,
        hard=False,
        source="domain",
        description="capturing material reduces cost; losing material increases it",
    ),
    Constraint(
        id="c_piece_safety",
        category="safety",
        weight=1.0,
        hard=False,
        source="domain",
        description="moving to a square the opponent can capture next reply is risky",
    ),
    Constraint(
        id="c_center_control",
        category="positional",
        weight=0.5,
        hard=False,
        source="domain",
        description="occupying or attacking central squares is good",
    ),
    Constraint(
        id="c_development",
        category="positional",
        weight=0.5,
        hard=False,
        source="domain",
        description="moving pieces from the back rank is good",
    ),
]
```

### Why legality is NOT in CONSTRAINTS

Legality (piece movement rules, no own-piece capture) is enforced by
`generate_candidates` **before** projection. Any move that violates piece
geometry or captures own pieces is never generated, so it never reaches
constraint evaluation. This keeps constraint evaluation focused on
spatiotemporal consequences (king safety after opponent reply) rather than
basic move legality.

### `evaluate_candidate` algorithm

`evaluate_candidate(projected, candidate, mode)` starts from a neutral baseline `cost = 0.5` and evaluates the projected board (`board`, `side_to_move`, `en_passant_square`, `castling_rights`, and `captured_piece_by_color`):

- **Hard (`c_king_safety`, `c_no_king_capture`):** Marks the candidate infeasible on step 1 (`side_to_move != color`) if our own king is left in check (`is_king_in_check(board, color)`), or if the move captured the opposing king.
- **Terminal checkmate / stalemate:** Returns `feasible=True, cost=0.0` immediately when we deliver checkmate (`side_to_move != color`). If the opponent checkmates us on step 2 (`side_to_move == color`), returns `cost=1.0` with `king_safety: opponent has checkmate` (keeping the move legal if mate is unavoidable). Stalemate scores `0.85` when ahead/equal in material or `0.45` when behind.
- **Soft (`c_check_given`):** Gives `-0.25` when delivering check, `+0.05` otherwise.
- **Soft (`c_material`):** Evaluates absolute material balance (`(my_material - opp_material) / 3900.0 * -0.4`) plus an explicit capture bonus (`min(0.8, captured_val / 100.0 * 0.3)`).
- **Soft (`c_piece_safety` & check threat):** Adds `+0.25` if the moved piece can be captured on `to_square` (`-0.05` if safe), plus `+0.15` if the opponent's step-2 reply delivers check.
- **Soft (`c_center_control`, `c_development`, activity, castling, repetition):** Rewards attacking enemy pieces (`-0.08` per target), occupying/attacking central squares (`d4`, `d5`, `e4`, `e5` and neighbors), developing pieces off the back rank (`-0.10`), and castling (`-0.20`); penalizes repeating an earlier board+turn state in `position_history` (`+0.30` up to `+0.50`).
- **Normalization:** Clamps `cost` to `[0.0, 1.0]`, computes `total_violation`, and returns `{feasible, hard_violations, soft_violations, total_violation, cost, cost_breakdown}` with breakdown keys `check`, `material`, `safety`, `positional`.

---

## Deep dive: `domains/chess/modes.py`

```python
MODES = {
    "normal": Mode(
        id="normal",
        domain="chess",
        active_object_classes=[
            "white_pawn", "white_knight", "white_bishop", "white_rook",
            "white_queen", "white_king",
            "black_pawn", "black_knight", "black_bishop", "black_rook",
            "black_queen", "black_king",
        ],
        action_schemas=["move"],
        constraints=[
            "c_king_safety",
            "c_no_king_capture",
            "c_check_given",
            "c_material",
            "c_piece_safety",
            "c_center_control",
            "c_development",
        ],
        fail_safe="game_over",
        allowed_transitions=[],  # Chess has no mode transitions
    ),
}
```

`fallback_modes(current_mode)` returns `[current_mode]` — chess has only one
mode, so there's nothing to fall back to. If `normal` produces no feasible
candidate, the engine goes directly to `game_over` fail-safe.

---

## Deep dive: `domains/chess/fail_safe.py`

```python
def game_over(world: WorldState) -> dict[str, Any]:
    ctx = world.context or {}
    board = ctx.get("board")
    side_to_move = ctx.get("side_to_move", "white")
    
    result = {
        "invoked": True,
        "hook": "game_over",
        "reason": "no feasible candidate",
    }
    
    if board is None:
        result["result"] = "no_board"
        result["message"] = "no board available; game cannot continue"
        return result
    
    if is_checkmate(board, side_to_move):
        winning = winner(board, side_to_move)
        result["result"] = "checkmate"
        result["winner"] = winning
        result["message"] = f"checkmate: {winning} wins"
        return result
    
    if is_stalemate(board, side_to_move):
        result["result"] = "stalemate"
        result["draw"] = True
        result["message"] = "stalemate: draw"
        return result

    if is_insufficient_material(board):
        result["result"] = "insufficient_material"
        result["draw"] = True
        result["message"] = "insufficient material: draw"
        return result

    if is_fifty_move_draw(halfmove_clock):
        result["result"] = "fifty_move_rule"
        result["draw"] = True
        result["message"] = "fifty-move rule: draw"
        return result
    
    result["result"] = "no_legal_move"
    result["message"] = "no legal move available; game over"
    return result
```

**Five possible outcomes:**
1. `checkmate` — the side to move is checkmated; opponent wins
2. `stalemate` — the side to move has no legal move but is not in check; draw
3. `insufficient_material` — neither side has mating material; draw
4. `fifty_move_rule` — `halfmove_clock >= 100`; draw
5. `no_legal_move` — fallback if no legal move is available

---

## Complete trace example: white to move from starting position

```
DecisionTrace trace_chess_0  domain=chess  mode=normal
  world_state_hash: 8f3a2b1c...
  snapshot_id: chess_0:8f3a2b1c

Working memory (5 objects):
  wp_e2 (salience=0.90, pinned=ego)
  wp_d2 (salience=0.85, pinned=ego)
  wp_e4_target (salience=0.70)
  bk_e8 (salience=0.65, pinned=goal-relevant)
  bq_d8 (salience=0.60)

Activation chain (2 links):
  → episode_042: e2-e4 in similar opening position, success
  → concept_white_pawn: piece properties (symbol=P, color=white)

Candidates in normal mode (20 evaluated):
  move(e2-e4)      FEASIBLE  violation=0.000000  cost=0.120000  ← SELECTED
  move(d2-d4)      FEASIBLE  violation=0.000000  cost=0.150000
  move(Nb1-c3)     FEASIBLE  violation=0.000000  cost=0.180000
  move(Ng1-f3)     FEASIBLE  violation=0.000000  cost=0.190000
  move(c2-c4)      FEASIBLE  violation=0.000000  cost=0.210000
  move(e2-e3)      FEASIBLE  violation=0.000000  cost=0.230000
  move(d2-d3)      FEASIBLE  violation=0.000000  cost=0.240000
  move(c2-c3)      FEASIBLE  violation=0.000000  cost=0.250000
  move(f2-f4)      FEASIBLE  violation=0.000000  cost=0.260000
  move(g2-g3)      FEASIBLE  violation=0.000000  cost=0.270000
  move(b2-b3)      FEASIBLE  violation=0.000000  cost=0.280000
  move(b2-b4)      FEASIBLE  violation=0.000000  cost=0.290000
  move(a2-a3)      FEASIBLE  violation=0.000000  cost=0.300000
  move(a2-a4)      FEASIBLE  violation=0.000000  cost=0.310000
  move(h2-h3)      FEASIBLE  violation=0.000000  cost=0.320000
  move(h2-h4)      FEASIBLE  violation=0.000000  cost=0.330000
  move(g2-g4)      FEASIBLE  violation=0.000000  cost=0.340000
  move(f2-f3)      FEASIBLE  violation=0.000000  cost=0.350000
  ... (infeasible: any move leaving king in check — none from start position)

SELECTED: move(e2-e4)  (mode=normal)
  reason: lowest cost among feasible candidates (center control, piece development)
  projection:
    step 1: white plays e2-e4
    step 2: black replies Nf6 (predicted from memory pattern)
    step 3: evaluate → king safe, material neutral, center contested
Final mode: normal
Budget: projections=20, elapsed_ms=4.1, exhausted=False
Fail-safe: not invoked
```

---

## Complete trace example: checkmate position

```
DecisionTrace trace_chess_1  domain=chess  mode=normal
  world_state_hash: 9e8d7c6b...
  snapshot_id: chess_1:9e8d7c6b

Working memory (2 objects):
  wk_e1 (salience=1.0, pinned=ego)
  bq_d1 (salience=0.95, pinned=goal-relevant)

Candidates in normal mode (0 evaluated):
  — no legal moves available —

SELECTED: none
Fail-safe invoked:
  invoked: True
  hook: game_over
  reason: no feasible candidate
  result: checkmate
  winner: black
  message: checkmate: black wins
Final mode: normal
Budget: projections=0, elapsed_ms=0.1, exhausted=False
```


<!--
  Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
  This program is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.
-->
# 15 — Tic-Tac-Toe Example

A walkthrough of ANYA's tic-tac-toe domain (`domains/tictactoe/` on `master`).
This document explains the domain with plain language, diagrams, and code
snippets.

**Domain maturity:** This is a **reference implementation** proving that ANYA's
core is domain-neutral. It is **not a hardened game-playing system** — it
demonstrates the framework's ability to model a simple 3x3 grid game, not
production-grade tic-tac-toe AI.

To run the domain directly through the ThoughtEngine:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 domains/tictactoe/run.py
```

Assumes you have read `01_introduction.md` and `02_architecture.md`.

---

## What the tic-tac-toe domain is

A 3×3 grid game: two players (`X` and `O`) take turns placing their mark in an
empty cell. The first to get three marks in a row (horizontal, vertical, or
diagonal) wins. If the board fills with no winner, it's a draw.

ANYA plays by reading the board into mark/cell objects, generating every empty
cell as a candidate placement, projecting each on a Thought Copy, evaluating
constraints (cell must be empty, turn ownership, win detected), and picking the
best feasible candidate — **no alpha-beta, no transposition tables, no learned
policy**. Classical symbolic recognition only.

---

## Domain-physics ordering (space → connectivity → goal → rules)

**Space:** a 3×3 grid of cells, positions numbered `1`..`9` row-major:

```
1 | 2 | 3
---------
4 | 5 | 6
---------
7 | 8 | 9
```

Position `1` is top-left; position `9` is bottom-right. Each square has grid
coordinates `(file, rank)` where file is left-to-right (0..2) and rank is
top-to-bottom (0..2).

**Connectivity:** each square connects to its orthogonal and diagonal neighbors
via the eight winning lines:

- Rows: `1-2-3`, `4-5-6`, `7-8-9`
- Columns: `1-4-7`, `2-5-8`, `3-6-9`
- Diagonals: `1-5-9`, `3-5-7`

**Goal:** get three of your own marks in any winning line. Success condition:
`has_won(world, own_color)`.

**Rules:** you may only place a mark in an empty cell (`cell_empty` hard
constraint); you may only move when it is your side's turn (`turn_ownership`
hard constraint); you may not make a move that lets the opponent already have a
winning line on the board.

---

## Object classes (`domains/tictactoe/objects.py`)

| Class | Symbol | Type | Actions |
|-------|--------|------|---------|
| mark | `X` / `O` | object (agent) | move |
| cell | `1`..`9` | context_fact | none |

Two object types:

**Mark object** (one per placed X/O):
```python
Object(
    id="mark_X_5",
    class_name="mark",
    class_type="object",
    agent_id="agent_X",
    domain_state={"piece_type": "mark", "color": "X", "square": "5", "has_moved": True},
    space={"position": [1.0, 1.0]},   # center square coords
    actions_allowed=["move"],
    salience=0.0,
    recognition_confidence=1.0,
    state="KNOWN",
)
```

**Cell object** (one per square, passive context fact):
```python
Object(
    id="cell_5",
    class_name="cell",
    class_type="context_fact",
    domain_state={"square": "5", "occupied": True, "by": "X"},
    space={"position": [1.0, 1.0]},
    actions_allowed=[],
    salience=0.0,
    recognition_confidence=1.0,
    state="KNOWN",
)
```

`POSITIONS = ["1", "2", ..., "9"]` and `POSITION_TO_COORD` maps each square to
its `(file, rank)` float tuple — this is the domain's spaciotemporal physics,
the physical layout on which the game rules layer.

`build_objects(board)` builds mark objects for every X/O on the board plus a
cell object for all 9 positions. `board` is a length-9 list where each entry is
`"X"`, `"O"`, or `None` (empty). Index 0 = position "1", index 8 = position "9".

---

## Reader (`domains/tictactoe/reader.py`)

`TicTacToeReader(PerceptionPlugin)` converts a 3×3 board array into mark/cell
objects:

| Field | Value |
|-------|-------|
| `name` | `"tictactoe_board_reader"` |
| `version` | `"0.1"` |
| `modalities` | `["structured"]` |
| `supported_domains` | `["tictactoe"]` |

`DEFAULT_BOARD = [None] * 9` — an empty starting board.

### Supported input types

| Input type | Handling |
|------------|----------|
| `None` | Uses `DEFAULT_BOARD` |
| `list` of length 9 (`"X"`/`"O"`/`None`) | Builds objects from the board |
| Anything else | Degraded frame, `errors=["board must have exactly 9 cells"]` |

### Return value

```python
PerceptionResult(
    frame_id="frame_0",
    timestamp=0.0,
    objects=[...mark and cell objects...],
    degraded=False,
    errors=[],
)
```

The Object Book recognizes marks by exact `class_name == "mark"` (symbolic
path, confidence 1.0). No visual signatures needed — pure symbolic recognition.

---

## Actions (`domains/tictactoe/actions.py`)

`SUPPORTED_ACTIONS = ["move"]` — the only primitive is `move` (place a mark).

`WIN_LINES` — the 8 winning triples:
```python
WIN_LINES = [
    ("1", "2", "3"), ("4", "5", "6"), ("7", "8", "9"),   # rows
    ("1", "4", "7"), ("2", "5", "8"), ("3", "6", "9"),   # columns
    ("1", "5", "9"), ("3", "5", "7"),                    # diagonals
]
```

### `generate_candidates(world, agent_id)`

Enumerates one candidate per empty cell for the side to move:

```python
{
    "action_id": "move(X -> 5)",
    "action": "move",
    "color": "X",
    "square": "5",
    "mark_id": "mark_X_5",
    "agent_id": "agent_X",
}
```

Candidates are sorted by `action_id` (deterministic). No move is generated for
an occupied cell — legality is enforced at generation time.

### `choose_agent_move(world, side)`

Deterministic greedy policy used during projection to predict the opponent's
reply. Priority order:

1. Take an immediate win (place a mark that completes a line).
2. Block the opponent's immediate win.
3. Take the center square (`"5"`).
4. Take a corner (`"1"`, `"3"`, `"7"`, `"9"`).
5. Otherwise take the first empty square.

### `apply_candidate(world, candidate)`

Applies a placement to a **Thought Copy only** (mutates the copy, not the real
world):

1. Reject if the target cell is already occupied (`cell_empty` hard constraint
   is also re-checked during constraint evaluation).
2. Add or update the mark object `mark_{color}_{square}`.
3. Update the cell context fact `cell_{square}` (`occupied=True`, `by=color`).
4. Switch `side_to_move` (`X` ↔ `O`).

### Helper functions

| Function | Purpose |
|----------|---------|
| `occupied_by(world, square)` | Color occupying the square, or `None` if empty |
| `mark_at(world, square, color)` | True if `color` has a mark on `square` |
| `has_won(world, color)` | True if `color` has 3 marks in a winning line |
| `empty_cells(world)` | List of unoccupied squares |
| `would_win(world, color, square)` | True if placing `color` on `square` completes a line |
| `is_terminal(world)` | True when the board is won or full |
| `square_index(square)` | Converts `"1"`..`"9"` to 0-based index |

---

## Constraints (`domains/tictactoe/constraints.py`)

`evaluate_candidate` is called by the engine **after** the candidate move has
been applied to the Thought Copy (and after the projected opponent reply). Cost
is lower-is-better: winning now is best; surviving threats next; then
positional preference (center, corners, edges).

### `CONSTRAINTS` list (4 constraints)

| ID | Category | Hard? | Weight | Meaning |
|----|----------|-------|--------|---------|
| `cell_empty` | legality | yes | 1.0 | target cell must be empty before placing a mark |
| `turn_ownership` | legality | yes | 1.0 | only the side to move may place a mark |
| `win_progress` | strategic | no | 0.4 | a move that completes a line scores progress toward the win |
| `center_preference` | strategic | no | 0.1 | taking the center square is mildly preferred |

### `evaluate_candidate` algorithm

```python
def evaluate_candidate(projected, candidate, mode) -> dict:
    color = candidate.get("color")
    square = candidate.get("square")
    opponent = "O" if color == "X" else "X"

    hard = []
    soft = []

    # --- Hard: cell must be empty / mark must be on target square ---
    occ = occupied_by(projected, square)
    if occ != color:
        hard.append(f"legality: {color} mark not on {square} after move")

    # --- Hard: opponent may not already have a winning line ---
    if has_won(projected, opponent):
        hard.append(f"legality: {opponent} completes a winning line")

    # --- Soft: did we win? ---
    won = has_won(projected, color) if color else False
    if won:
        soft.append(f"strategic: {color} completes a winning line")
        cost = 0.0   # best possible outcome
    else:
        threats = sum(
            1 for sq in empty_cells(projected)
            if would_win(projected, color, sq)
        )
        if threats > 0:
            cost = 0.05          # fork / surviving threat
        elif square == "5":
            cost = 0.1           # center preference
        elif square in ("1", "3", "7", "9"):
            cost = 0.2           # corner
        else:
            cost = 0.3           # edge

    feasible = len(hard) == 0
    return {
        "feasible": feasible,
        "hard_violations": hard,
        "soft_violations": soft,
        "soft_score": 1.0 if won else 0.0,
        "total_violation": 0.0 if feasible else 1.0,
        "cost": cost,
        "cost_breakdown": {"positional": cost},
    }
```

`turn_ownership` is enforced by `active_agent_ids` (only `agent_{side}` acts)
and `predict_agent_action`, so it is not re-checked in `evaluate_candidate`.

---

## Modes (`domains/tictactoe/modes.py`)

Tic-tac-toe is single-mode: `normal`.

```python
MODES = {
    "normal": Mode(
        id="normal",
        domain="tictactoe",
        active_object_classes=["mark", "cell"],
        action_schemas=["move"],
        constraints=["cell_empty", "turn_ownership", "win_progress", "center_preference"],
        fail_safe="game_over",
        allowed_transitions=[],
    ),
}
```

`fallback_modes(current_mode)` returns `[current_mode]`. If `normal` produces
no feasible candidate (board full), the engine goes directly to `game_over`
fail-safe.

---

## Fail-safe (`domains/tictactoe/fail_safe.py`)

```python
def game_over(world) -> dict:
    side = world.context.get("side_to_move", "unknown")
    winner = None
    for color in ("X", "O"):
        if has_won(world, color):
            winner = color
            break

    if winner:
        result = "win"
        message = f"{winner} wins; no further moves."
    else:
        result = "draw"
        message = "board full with no winner; game is a draw."

    return {
        "invoked": True,
        "hook": "game_over",
        "result": result,
        "message": message,
        "side_to_move": side,
        "winner": winner,
    }
```

Triggered when no feasible move remains — the board is full (draw) or no legal
placement exists. Never emits an illegal move.

---

## Profile (`domains/tictactoe/config.py`)

### `TicTacToeProfile(DomainProfile)`

```python
class TicTacToeProfile(DomainProfile):
    def __init__(self):
        super().__init__(
            name="tictactoe",
            state_schema={"fields": ["piece_type", "color", "square", "has_moved"]},
            state_space="grid",
            time_kind="discrete",
            signature_channels={},       # No visual signatures
            relation_vocabulary={},      # No derived relations
            action_schemas=[
                ActionSchema(
                    name="move", primitive="move",
                    parameters={
                        "color": "Color",
                        "square": "Square",
                        "mark_id": "ObjectId",
                    },
                    supported_domains=["tictactoe"],
                ),
            ],
            conflict_rules=[],           # No conflict rules
            policy_features={},
            teacher_predicates={},
            modes=dict(MODES),           # {"normal": Mode(...)}
            constraints=list(CONSTRAINTS),
            constraint_precedence=["legality", "strategic"],
            fail_safe="game_over",
            configuration={
                "unknown_policy": "strict",
                "budget_ms": 1000,
            },
        )
```

### Hooks

| Hook | Implementation |
|------|---------------|
| `make_book()` | `ObjectBook(list(OBJECT_CLASSES))` — mark + cell concepts |
| `make_world(board, side_to_move="X")` | Reader → objects → `WorldState` with goal "get three marks in a row" |
| `generate_candidates(world, agent_id)` | One candidate per empty cell |
| `apply_candidate(world, candidate)` | Place mark, switch side to move |
| `evaluate_candidate(projected, candidate, mode)` | Constraint evaluation above |
| `find_at_risk(world)` | Returns our mark id if opponent has a winning move available |
| `fallback_modes(current_mode)` | `[current_mode]` |
| `invoke_fail_safe(world)` | `game_over(world)` |
| `active_agent_ids(world)` | `[f"agent_{side}"]` (turn-based) |
| `predict_agent_action(world, agent_id)` | `choose_agent_move(world, side)` — deterministic greedy reply |
| `is_terminal(world)` | `has_won` or board full |
| `constraint_is_hard(constraint, mode)` | `constraint.hard` |
| `conflict_is_hard(event, mode)` | `severity == "hard"` |
| `goal_deadline_exceeded(goal, candidate)` | `False` (no deadlines) |

`PROFILE = TicTacToeProfile()` — module-level singleton.

---

## Complete decision trace example

**Board:**
```
X | . | .
---------
. | O | .
---------
. . | X
```
Side to move: `X`. Board as list: `["X", None, None, None, "O", None, None, None, "X"]`.

```
DecisionTrace trace_ttt_0  domain=tictactoe  mode=normal
  world_state_hash: a1b2c3d4...
  snapshot_id: world_0:a1b2c3d4

Working memory (2 objects):
  mark_X_1 (salience=0.0)
  mark_O_5 (salience=0.0)

Activation chain (0 links):
  — no prior episodes in memory —

Candidates in normal mode (6 evaluated):
  move(X -> 2)   FEASIBLE  violation=0.000000  cost=0.300000  (edge)
  move(X -> 3)   FEASIBLE  violation=0.000000  cost=0.200000  (corner)
  move(X -> 4)   FEASIBLE  violation=0.000000  cost=0.300000  (edge)
  move(X -> 6)   FEASIBLE  violation=0.000000  cost=0.300000  (edge)
  move(X -> 7)   FEASIBLE  violation=0.000000  cost=0.200000  (corner)
  move(X -> 8)   FEASIBLE  violation=0.000000  cost=0.300000  (edge)
  move(X -> 5)   FEASIBLE  violation=0.000000  cost=0.100000  ← SELECTED (center)
  (move(X -> 1), move(X -> 9) pruned: occupied)

SELECTED: move(X -> 5)  (mode=normal)
  reason: lowest cost among feasible candidates (center preference)
  projection:
    step 1: X plays 5 (center)
    step 2: O replies 3 (corner, predicted by choose_agent_move)
    step 3: evaluate → king safe [sic: no king], material neutral, no win yet
Final mode: normal
Budget: projections=6, elapsed_ms=0.8, exhausted=False
Fail-safe: not invoked
```

---

## Complete trace example: terminal (win)

**Board:** `X` has marks on `1`, `5`, `9` (diagonal win). Side to move: `O`.

```
DecisionTrace trace_ttt_1  domain=tictactoe  mode=normal
  domain=tictactoe  mode=normal

Working memory (3 objects):
  mark_X_1 (salience=0.0)
  mark_X_5 (salience=0.0)
  mark_X_9 (salience=0.0)

Candidates in normal mode (0 evaluated):
  — board already won; no legal placement —

SELECTED: none
Fail-safe invoked:
  invoked: True
  hook: game_over
  result: win
  winner: X
  message: X wins; no further moves.
  side_to_move: O
Final mode: normal
Budget: projections=0, elapsed_ms=0.1, exhausted=False
```

---

## Complete trace example: terminal (draw)

**Board:** full, no winner. Side to move: `X`.

```
DecisionTrace trace_ttt_2  domain=tictactoe  mode=normal

Candidates in normal mode (0 evaluated):
  — board full; no empty cells —

SELECTED: none
Fail-safe invoked:
  invoked: True
  hook: game_over
  result: draw
  winner: None
  message: board full with no winner; game is a draw.
  side_to_move: X
Final mode: normal
Budget: projections=0, elapsed_ms=0.1, exhausted=False
```

---

## Implementation & tests

- Code: `domains/tictactoe/` on `master` (~707 lines across 10 files).
- Entry point: `domains/tictactoe/run.py` (runs one decision through `ThoughtEngine`).
- Policy helpers: `domains/tictactoe/policy.py` (`winning_move_available`, `center_is_free`).
- Tests: there is **no dedicated** `tests/domains/test_tictactoe.py` suite yet — the domain is a lightweight reference profile, not a full showcase like chess or maze. See `01_introduction.md` line 306.
- Related docs: `05_chess_example.md`, `06_maze_example.md`, `07_terrain_example.md`.

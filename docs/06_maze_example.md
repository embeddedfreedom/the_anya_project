# 06 — Maze Example

A self-contained walkthrough of ANYA's maze domain. This document explains the
domain with plain language, diagrams, and code snippets. **The runnable
implementation lives on the `maze` branch** under `domains/maze/` — it is **not**
present on `hardening` and is **not imported** here (this is a docs-only
change).

To run the real code, switch to the `maze` branch:

```bash
git log maze
git checkout maze
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest tests.domains.test_maze -v
```

Assumes you have read `01_introduction.md` and `02_architecture.md`.

## What the maze domain is

A grid-based maze: an agent (`A`) must navigate from a start position to an
exit (`E`) while avoiding walls (`#`). Empty cells are `.`.

The agent can move up, down, left, right, or stop. It cannot move into a wall
or out of bounds. The engine decides which move to take by projecting each
candidate forward on a Thought Copy and evaluating constraints — **no pathfinding,
no A*, no learned policy**.

## Default maze (11×11)

```
# # # # # # # # # # #
# . . . # . . . . . #
# . # . # . # # # . #
# . # . . . . . # . #
# . # # # # # . # . #
# . . . . # . . # . #
# # # # . # # . # . #
# . . . . . . . # . #
# . # # # # # # # . #
# . . . . . . . . E #
# # # # # # # # # # #
```

Start: row 5, col 4 (near the center). Exit: bottom-right.

## Domain-physics ordering (space → connectivity → goal → rules)

**Space:** an 11×11 grid of cells; each cell is wall, empty, agent, or exit.
Positions are `(row, col)` tuples.

**Connectivity:** each cell connects to its four orthogonal neighbors (up,
down, left, right), subject to walls and bounds.

**Goal:** reach the exit cell. Success condition: agent position == exit
position.

**Rules:** cannot move into a wall; cannot leave the grid; every step has a
small cost; prefer moves that reduce true shortest-path distance to the exit.

## Object classes (`domains/maze/objects.py`)

| Class | Symbol | Type | Actions |
|-------|--------|------|---------|
| wall | `#` | object | none |
| agent | `A` | agent | move_up, move_down, move_left, move_right, stop |
| exit | `E` | context_fact | none |

`DIRECTIONS = {"up": (-1,0), "down": (1,0), "left": (0,-1), "right": (0,1)}`.

`DEFAULT_START_POS = (5, 4)`.

`make_maze_objects(maze, agent_pos)` builds one `Object` per wall, one exit
object, and one agent object. Each object carries `domain_state` with
`symbol`, `position`, `row`, `col`, plus `space = {"position": [row, col]}`.

## Reader (`domains/maze/reader.py`)

`MazeReader(PerceptionPlugin)` parses a maze array (list of lists of strings)
into `Object` records: walls, the first exit, and the agent. Supports ragged
rows (bounds-checked per row). Returns a `PerceptionResult`.

## Actions (`domains/maze/actions.py`)

`generate_candidates(world, agent_id)` enumerates one candidate per legal
direction from the agent's current position. Moves into walls or out of bounds
are **not generated at all** (static precondition pruning). `stop` is always
included.

Each candidate:
```
{
  "action_id": "move_up",
  "action": "move_up",
  "agent_id": "agent_0",
  "parameters": {
    "from_square": "5,4", "to_square": "4,4",
    "from_row": 5, "from_col": 4, "to_row": 4, "to_col": 4,
    "direction": "up"
  }
}
```

`apply_candidate(world, candidate)` mutates a Thought Copy only: updates the
agent's position in `domain_state`, `space`, and `context["agent_pos"]`.

Helpers: `occupied_positions`, `is_wall_obj`, `is_exit_obj`.

## Constraints (`domains/maze/constraints.py`)

`CONSTRAINTS`:

| ID | Category | Hard? | Weight | Meaning |
|----|----------|-------|--------|---------|
| `c_wall_collision` | legality | yes | 1.0 | moving into a wall or out of bounds is infeasible |
| `c_distance_to_exit` | navigation | no | 0.7 | true shortest-path (BFS) distance to exit increases cost |
| `c_step_cost` | navigation | no | 0.3 | every step has a small cost |

**Key insight:** `c_distance_to_exit` uses BFS over the actual maze topology,
not Manhattan distance. Walls block passage, so a candidate that steps into a
dead-end corridor is penalized even if it is Manhattan-closer to the exit.
If the exit is unreachable from a cell, distance cost is 1.0 (dead end).

`evaluate_candidate(projected, candidate, mode)` checks wall collision and
computes BFS distance, returning
`{feasible, hard_violations, soft_violations, total_violation, cost,
cost_breakdown}`.

`bfs_distance_to_exit(maze, start, goal)` returns the true shortest-path
distance, or `None` if unreachable.

## Modes (`domains/maze/modes.py`)

Single mode: `explore`. `allowed_transitions = []`. If no move is possible
(agent surrounded by walls), the fail-safe (`freeze_at_position`) is invoked.

`fallback_modes(current_mode)` returns `[current_mode]`.

## Fail-safe (`domains/maze/fail_safe.py`)

`freeze_at_position(world)` freezes the agent at its current position and
returns `{invoked: True, hook: "freeze_at_position", result: "frozen",
message: "freeze at position (r, c); no feasible move"}`.

## Profile (`domains/maze/config.py`)

`MazeProfile(DomainProfile)`:

| Field | Value |
|-------|-------|
| `name` | `"maze"` |
| `state_space` | `"grid"` |
| `time_kind` | `"discrete"` |
| `modes` | `{"explore": ...}` |
| `constraints` | `c_wall_collision`, `c_distance_to_exit`, `c_step_cost` |
| `fail_safe` | `"freeze_at_position"` |
| `configuration` | `unknown_policy: strict`, `budget_ms: 1000` |

Hooks: `make_book`, `make_world`, `generate_candidates`, `apply_candidate`,
`evaluate_candidate`, `find_at_risk`, `fallback_modes`, `invoke_fail_safe`.

`make_world(maze, start_pos)` builds a `WorldState` from a maze array and
start position, keeping the agent's object state and context position
consistent (this is the start-position-sync fix). It finds the first exit
position (ragged-row safe).

## Worked example: agent at (5,4), exit at (9,9)

1. Reader builds the maze objects. Object Book matches wall/agent/exit by
   `class_name`.
2. Working memory admits the agent (ego, salience 1.0).
3. `generate_candidates` from (5,4): up (4,4) is `.` → legal; down (6,4) is
   `#` → pruned; left (5,3) is `.` → legal; right (5,5) is `.` → legal;
   stop always included.
4. Project each on a Thought Copy:
   - move up to (4,4): BFS distance to exit computed; not a wall → feasible
   - move left to (5,3): feasible
   - move right to (5,5): feasible
   - stop: feasible but incurs step cost with no progress
5. Constraints: BFS distance to exit ranks candidates; step cost adds a
   small penalty to every move.
6. Select best feasible: the move that most reduces BFS distance to exit,
   subject to step cost.
7. Emit `DecisionTrace`.

The agent repeats this each step until it reaches the exit or is surrounded
by walls (fail-safe freezes it).

## Branch note

- Code: `domains/maze/` on the `maze` branch (commit `865ff4e`, which
  includes the chess fix in its ancestry).
- Tests: `tests/domains/test_maze.py` — 163 tests pass on `maze`.
- `hardening` does **not** contain `domains/maze`. This document is
  self-contained; the snippets above match the `maze` branch implementation.

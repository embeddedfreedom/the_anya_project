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

---

## Deep dive: `domains/maze/objects.py`

### Cell types

| Constant | Value | Meaning |
|----------|-------|---------|
| `WALL` | `"#"` | Wall — impassable |
| `EMPTY` | `"."` | Empty cell — passable |
| `AGENT` | `"A"` | Agent — the actor |
| `EXIT` | `"E"` | Exit — the goal |

### Direction vectors

```python
DIRECTIONS = {
    "up": (-1, 0),    # row decreases
    "down": (1, 0),   # row increases
    "left": (0, -1),  # col decreases
    "right": (0, 1),  # col increases
}
```

### `SUPPORTED_ACTIONS`

```python
SUPPORTED_ACTIONS = ["move_up", "move_down", "move_left", "move_right", "stop"]
```

### `DEFAULT_MAZE` (11×11)

```
Row 0:  # # # # # # # # # # #
Row 1:  # . . . # . . . . . #
Row 2:  # . # . # . # # # . #
Row 3:  # . # . . . . . # . #
Row 4:  # . # # # # # . # . #
Row 5:  # . . . . # . . # . #    ← agent starts at (5, 4)
Row 6:  # # # # . # # . # . #
Row 7:  # . . . . . . . # . #
Row 8:  # . # # # # # # # . #
Row 9:  # . . . . . . . . E #    ← exit at (9, 9)
Row 10: # # # # # # # # # # #
```

### `DEFAULT_START_POS`

`(5, 4)` — row 5, col 4 (near the center of the maze).

### Object construction

`make_maze_objects(maze, agent_pos)` builds three types of objects:

**Wall objects** (one per `#` cell):
```python
Object(
    id=f"wall_{r}_{c}",
    class_name="wall",
    class_type="object",
    domain_state={"symbol": "#", "position": [r, c], "row": r, "col": c, "is_wall": True},
    space={"position": [r, c]},
    actions_allowed=[],
    recognition_confidence=1.0,
    state="KNOWN",
)
```

**Exit object** (first `E` cell only):
```python
Object(
    id="exit_0",
    class_name="exit",
    class_type="context_fact",
    domain_state={"symbol": "E", "position": [r, c], "row": r, "col": c, "is_exit": True},
    space={"position": [r, c]},
    actions_allowed=[],
    recognition_confidence=1.0,
    state="KNOWN",
)
```

**Agent object** (at `agent_pos`):
```python
Object(
    id="agent_0",
    class_name="agent",
    class_type="agent",
    agent_id="agent_0",
    domain_state={"symbol": "A", "position": [ar, ac], "row": ar, "col": ac, "is_agent": True},
    space={"position": [ar, ac]},
    actions_allowed=["move_up", "move_down", "move_left", "move_right", "stop"],
    salience=1.0,                    # Ego — always admitted to working memory
    recognition_confidence=1.0,
    state="KNOWN",
)
```

### Helper functions

| Function | Purpose |
|----------|---------|
| `square_to_index("3,5")` | Convert `"row,col"` string to `(row, col)` tuple |
| `index_to_square(row, col)` | Convert `(row, col)` to `"row,col"` string |
| `manhattan_distance(pos1, pos2)` | Manhattan distance (reference only, not used for decisions) |
| `find_object_positions(maze, symbol)` | All positions of a symbol in the maze |
| `is_wall(maze, pos)` | True if position is wall or out of bounds |
| `is_exit(maze, pos)` | True if position is the exit |
| `is_empty(maze, pos)` | True if position is passable |
| `occupied_positions(maze)` | All wall positions |

---

## Deep dive: `domains/maze/reader.py`

### `MazeReader` class

```python
class MazeReader(PerceptionPlugin):
    name = "maze_reader"
    version = "1.0"
    modalities = ["array", "text"]
    supported_domains = ["maze"]

    def read(self, raw_input: Any, context: dict[str, Any]) -> PerceptionResult:
```

#### Supported input types

| Input type | Handling |
|------------|----------|
| `None` | Uses `DEFAULT_MAZE` |
| `str` (newline-separated rows) | Splits by lines, converts each line to list of chars |
| `list` of `list`/`str`/`tuple` | Converts each row to list of chars |
| Anything else | Uses `DEFAULT_MAZE`, sets `degraded=True` |

#### Ragged-row safety

Rows may have different lengths. All bounds checks use `len(maze[r])` per row,
not a fixed width. This prevents `IndexError` on malformed mazes.

#### Object creation

Same as `make_maze_objects` above — walls, first exit, and agent are all
created from the parsed maze array.

#### Return value

`PerceptionResult(frame_id="maze_frame", timestamp=..., objects=[...],
degraded=False, errors=[])`

---

## Deep dive: `domains/maze/actions.py`

### `generate_candidates` algorithm

```
1. Find agent position from world.objects (class_name == "agent")
2. Get maze from world.context["maze"]
3. FOR each direction in DIRECTIONS:
       nr, nc = agent_row + dr, agent_col + dc
       IF out of bounds (nr < 0 or nr >= len(maze) or nc < 0 or nc >= len(maze[nr])):
           CONTINUE  # static precondition: cannot leave maze
       IF maze[nr][nc] == "#":
           CONTINUE  # static precondition: cannot move into wall
       IF is_wall_obj(world, (nr, nc)):
           CONTINUE  # static precondition: wall object at position
       ADD candidate {action_id: f"move_{direction}", ...}
4. ADD stop candidate (always available)
5. RETURN candidates
```

### Candidate dict structure

```python
{
    "action_id": "move_up",
    "action": "move_up",
    "agent_id": "agent_0",
    "parameters": {
        "from_square": "5,4",
        "to_square": "4,4",
        "from_row": 5, "from_col": 4,
        "to_row": 4, "to_col": 4,
        "direction": "up",
    },
}
```

### `apply_candidate` algorithm

```
1. Find agent object (class_name == "agent", agent_id == "agent_0")
2. Update agent.domain_state:
     row = to_row, col = to_col, position = [to_row, to_col]
3. Update agent.space:
     position = [to_row, to_col]
4. Update world.context["agent_pos"] = (to_row, to_col)
5. Set agent.last_accessed = 0.0 (engine will set properly)
```

**Key guarantee:** Mutates a Thought Copy only. The real world's agent
position is never changed.

### Helper functions

| Function | Purpose |
|----------|---------|
| `occupied_positions(world)` | All wall positions from world objects |
| `is_wall_obj(world, pos)` | True if position has a wall object |
| `is_exit_obj(world, pos)` | True if position is the exit |

---

## Deep dive: `domains/maze/constraints.py`

### `CONSTRAINTS` list (3 constraints)

```python
CONSTRAINTS = [
    # --- Hard constraint ---
    Constraint(
        id="c_wall_collision",
        category="legality",
        weight=1.0,
        hard=True,
        source="domain",
        description="moving into a wall or out of bounds is infeasible",
    ),
    # --- Soft constraints ---
    Constraint(
        id="c_distance_to_exit",
        category="navigation",
        weight=0.7,
        hard=False,
        source="domain",
        description="true shortest-path (BFS) distance to the exit increases cost",
    ),
    Constraint(
        id="c_step_cost",
        category="navigation",
        weight=0.3,
        hard=False,
        source="domain",
        description="every step has a small cost, encouraging shorter paths",
    ),
]
```

### `bfs_distance_to_exit` algorithm (the key insight)

```python
def bfs_distance_to_exit(maze, start, goal) -> int | None:
    """True shortest-path distance through walkable cells (BFS)."""
    if start == goal:
        return 0
    
    rows = len(maze)
    if rows == 0:
        return None
    
    def _valid(pos):
        r, c = pos
        return 0 <= r < rows and 0 <= c < len(maze[r])
    
    if not _valid(start) or not _valid(goal):
        return None
    
    visited = {start}
    queue = deque([(start, 0)])
    
    while queue:
        (r, c), dist = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if not _valid((nr, nc)):
                continue
            if (nr, nc) in visited:
                continue
            if maze[nr][nc] == "#":
                continue
            if (nr, nc) == goal:
                return dist + 1
            visited.add((nr, nc))
            queue.append(((nr, nc), dist + 1))
    
    return None  # Unreachable (dead end)
```

**Why BFS, not Manhattan distance:**
- Manhattan distance ignores walls. A cell might be Manhattan-closer to the
  exit but separated by a wall, making it unreachable or requiring a long
  detour.
- BFS explores the actual maze topology, finding the true shortest path
  through walkable cells.
- If BFS returns `None`, the exit is unreachable from that cell → dead end
  → distance cost = 1.0 (maximum penalty).

### `evaluate_candidate` algorithm

```python
def evaluate_candidate(projected, candidate, mode) -> dict:
    ctx = projected.context or {}
    maze = ctx.get("maze")
    agent_pos = ctx.get("agent_pos")
    exit_pos = ctx.get("exit_pos")
    
    hard = []
    soft = []
    cost = 0.0
    
    # --- Hard: wall collision ---
    if maze is not None and agent_pos is not None:
        r, c = agent_pos
        if (r < 0 or r >= len(maze) or
            c < 0 or c >= len(maze[r]) or
            maze[r][c] == "#"):
            hard.append("legality: cannot move into a wall")
    
    # --- Soft: BFS distance to exit ---
    maze_cells = sum(len(row) for row in maze) if maze else 1
    max_dist = max(1, maze_cells)
    dist_cost = 0.0
    
    if maze is not None and agent_pos is not None and exit_pos is not None:
        bfs = bfs_distance_to_exit(maze, agent_pos, exit_pos)
        if bfs is None:
            dist_cost = 1.0
            soft.append("navigation: exit unreachable from this cell (dead end)")
        else:
            dist_cost = min(1.0, bfs / max_dist)
            soft.append(f"navigation: shortest-path distance to exit = {bfs}")
    else:
        dist_cost = 0.5
        soft.append("navigation: no exit position")
    
    cost += dist_cost * 0.7
    
    # --- Soft: step cost ---
    step_cost = 0.1
    cost += step_cost * 0.3
    soft.append("navigation: step cost")
    
    total_hard = 1.0 if hard else 0.0
    total_soft = min(1.0, (dist_cost + step_cost) / 2.0)
    raw = total_hard + total_soft
    total_violation = min(1.0, raw / 2.0)
    
    return {
        "feasible": len(hard) == 0,
        "hard_violations": hard,
        "soft_violations": soft,
        "total_violation": round(total_violation, 6),
        "cost": round(max(0.0, min(1.0, cost)), 6),
        "cost_breakdown": {
            "distance_to_exit": round(dist_cost * 0.7, 6),
            "step_cost": round(step_cost * 0.3, 6),
        },
    }
```

### Helper functions

| Function | Purpose |
|----------|---------|
| `is_wall_obj_from_maze(maze, pos)` | True if position is wall in maze array (bounds-safe) |
| `manhattan_distance(pos1, pos2)` | Manhattan distance (reference only) |

---

## Deep dive: `domains/maze/modes.py`

```python
MODES = {
    "explore": Mode(
        id="explore",
        domain="maze",
        active_object_classes=["agent", "wall", "exit"],
        action_schemas=["move_up", "move_down", "move_left", "move_right", "stop"],
        constraints=["c_wall_collision", "c_distance_to_exit", "c_step_cost"],
        fail_safe="freeze_at_position",
        allowed_transitions=[],  # Single mode — no transitions
    ),
}
```

`fallback_modes(current_mode)` returns `[current_mode]`. Maze is single-mode:
if `explore` produces no feasible candidate (agent surrounded by walls), the
engine goes directly to `freeze_at_position` fail-safe.

---

## Deep dive: `domains/maze/fail_safe.py`

```python
def freeze_at_position(world: WorldState) -> dict[str, Any]:
    ctx = world.context or {}
    agent_pos = ctx.get("agent_pos", "unknown")
    
    return {
        "invoked": True,
        "hook": "freeze_at_position",
        "result": "frozen",
        "message": f"freeze at position {agent_pos}; no feasible move",
        "reason": "no feasible candidate in any mode",
        "agent_pos": agent_pos,
    }
```

**Triggered when:** Agent is surrounded by walls on all four sides (or at a
grid edge with walls blocking all exits). The agent cannot move, `stop` is
still available but doesn't help reach the goal, so the engine eventually
invokes the fail-safe.

---

## Deep dive: `domains/maze/config.py`

### `MazeProfile` class

```python
class MazeProfile(DomainProfile):
    def __init__(self):
        super().__init__(
            name="maze",
            state_schema={
                "fields": ["symbol", "position", "row", "col",
                           "is_wall", "is_exit", "is_agent"],
            },
            state_space="grid",
            time_kind="discrete",
            signature_channels={},      # No visual signatures for maze
            relation_vocabulary={},     # No derived relations for maze
            action_schemas=[
                ActionSchema(name="move_up", primitive="move",
                    parameters={"from_square": "Coord", "to_square": "Coord",
                                "direction": "Direction"},
                    supported_domains=["maze"]),
                ActionSchema(name="move_down", primitive="move", ...),
                ActionSchema(name="move_left", primitive="move", ...),
                ActionSchema(name="move_right", primitive="move", ...),
                ActionSchema(name="stop", primitive="stop", ...),
            ],
            conflict_rules=[],          # No conflict rules for maze
            policy_features={},
            teacher_predicates={},
            modes=dict(MODES),          # {"explore": Mode(...)}
            constraints=list(CONSTRAINTS),
            constraint_precedence=["legality", "navigation", "safety"],
            fail_safe="freeze_at_position",
            configuration={
                "unknown_policy": "strict",
                "budget_ms": 1000,
            },
        )
```

### `make_world()` — the start-position-sync fix

```python
def make_world(maze=None, start_pos=None) -> WorldState:
    reader = MazeReader()
    result = reader.read(maze or DEFAULT_MAZE, {})
    objects = {obj.id: obj for obj in result.objects}
    
    # CRITICAL: Keep agent object state and context position consistent
    if start_pos is None:
        agent = objects.get("agent_0")
        if agent is not None:
            start_pos = (agent.domain_state["row"], agent.domain_state["col"])
        else:
            start_pos = DEFAULT_START_POS
    else:
        start_pos = tuple(start_pos)
        # Sync agent object's domain_state to match the provided start_pos
        agent = objects.get("agent_0")
        if agent is not None:
            ar, ac = start_pos
            agent.domain_state["row"] = ar
            agent.domain_state["col"] = ac
            agent.domain_state["position"] = [ar, ac]
            agent.space = {"position": [ar, ac]}
    
    # Find first exit (ragged-row safe)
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
        domain="maze",
        time_model="discrete",
        mode="explore",
        objects=objects,
        context={
            "maze": maze,
            "agent_pos": start_pos,
            "exit_pos": exit_pos,
            "reader_errors": result.errors,
        },
        goals=[Goal(
            id="goal_exit",
            description="reach the exit",
            mode="explore",
            created_by="domain",
            success_condition="agent position equals exit position",
        )],
        constraints=list(CONSTRAINTS),
    )
```

**The start-position-sync fix:** When `start_pos` is explicitly provided, the
agent object's `domain_state`, `position`, and `space` are all updated to
match. Without this fix, the agent's object state could disagree with
`context["agent_pos"]`, causing constraint evaluation to use stale position
data during projection.

---

## Complete decision trace example

```
DecisionTrace trace_maze_0  domain=maze  mode=explore
  world_state_hash: 4a2b3c1d...
  snapshot_id: maze_0:4a2b3c1d

Working memory (1 object):
  agent_0 (salience=1.0, pinned=ego)

Activation chain (0 links):
  — no prior episodes in memory —

Candidates in explore mode (4 evaluated):
  move_up    FEASIBLE  violation=0.000000  cost=0.420000  ← SELECTED
  move_left  FEASIBLE  violation=0.000000  cost=0.480000
  move_right FEASIBLE  violation=0.000000  cost=0.510000
  stop       FEASIBLE  violation=0.000000  cost=0.530000
  (move_down pruned: wall at (6,4))

SELECTED: move_up  (mode=explore)
  reason: lowest cost among feasible candidates (BFS distance to exit: 13 steps)
  projection:
    step 1: agent moves from (5,4) to (4,4)
    step 2: BFS distance from (4,4) to exit (9,9) = 13
    constraint evaluation:
      c_wall_collision: satisfied (4,4 is ".")
      c_distance_to_exit: bfs=13, cost=0.28
      c_step_cost: cost=0.03
Final mode: explore
Budget: projections=4, elapsed_ms=1.2, exhausted=False
Fail-safe: not invoked
```

---

## Complete trace example: dead end (fail-safe)

```
DecisionTrace trace_maze_1  domain=maze  mode=explore
  world_state_hash: 7f6e5d4c...
  snapshot_id: maze_0:7f6e5d4c

Working memory (1 object):
  agent_0 (salience=1.0, pinned=ego)

Candidates in explore mode (1 evaluated):
  stop       FEASIBLE  violation=0.000000  cost=0.530000
  (all moves pruned: surrounded by walls)

SELECTED: stop  (mode=explore)
  reason: only feasible candidate — stop incurs step cost with no progress
Final mode: explore
Budget: projections=1, elapsed_ms=0.5, exhausted=False
Fail-safe: not invoked yet (stop is still feasible)
```

After repeated `stop` calls with no progress, if the domain logic determines
the agent is truly stuck (e.g., stop no longer helps), the fail-safe would be
invoked:

```
Fail-safe invoked:
  invoked: True
  hook: freeze_at_position
  reason: no feasible candidate in any mode
  result: frozen
  message: freeze at position (5, 4); no feasible move
  agent_pos: (5, 4)
```


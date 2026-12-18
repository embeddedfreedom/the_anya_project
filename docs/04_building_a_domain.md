# 04 — Building a Domain

Step-by-step guide to adding a new domain to ANYA. Assumes you have read
`01_introduction.md` and `02_architecture.md`. No AI knowledge required.

## The golden rule

Every domain plugs in through exactly one extension point: the
`DomainProfile` (`core/profile.py`). The core never imports a domain module.
All domain semantics enter through the profile's fields and hooks.

The domain-physics-before-rules ordering applies: describe **space →
connectivity → goal → rules**, in that order. Do not start by writing a
search or a policy.

## Forbidden approaches (never use these)

- Neural networks, LLMs, embeddings, gradient training
- Minimax / alpha-beta, transposition tables, iterative deepening
- Opening books, endgame tablebases, self-play tuned evaluation
- Learned / neural policies

All reasoning is classical, deterministic, and rule-based.

## The five files every domain needs

A domain lives in `domains/<name>/` and typically has:

| File | Purpose |
|------|---------|
| `__init__.py` | Re-exports `PROFILE`, profile class, reader, `make_book`, `make_world`, helpers |
| `objects.py` | Object class definitions / factory helpers |
| `reader.py` | `PerceptionPlugin` subclass that turns raw input into `Object`s |
| `config.py` | `DomainProfile` subclass + `make_book`, `make_world`, `PROFILE` |
| `actions.py` | `generate_candidates` and `apply_candidate` |

Optional but common:

| File | Purpose |
|------|---------|
| `constraints.py` | `CONSTRAINTS` list + `evaluate_candidate` |
| `modes.py` | `MODES` dict + `fallback_modes` |
| `fail_safe.py` | Fail-safe hook function |
| `policy.py` | Domain-specific `predict_agent_action` / `derive_intentions` |

## Step 0 — Pick your domain's shape

Answer these questions before writing code:

1. **Space:** What is the world made of? (squares, grid cells, lanes, slots)
2. **Connectivity:** How do things relate? (attacks, blocks, depends on)
3. **Goal:** What are we trying to achieve? (checkmate, reach exit, finish jobs)
4. **Rules:** What may or may not be done? (no walls, no own pieces, no deadlines)

## Step 1 — Define object classes (`objects.py`)

Create `Concept` records (from `core.book`) for each object type, plus factory
helpers that build `Object` records (from `core.object`).

Each object needs: `id`, `class_name`, `class_type`, `domain_state`,
`actions_allowed`. Optional: `space`, `kinematics`, `signature`, `agent_id`.

Example (chess piece):

```python
from core.object import Object

def make_piece_object(piece_id, symbol, color, square):
    return Object(
        id=piece_id,
        class_name=f"{color}_{symbol}",   # e.g. "white_pawn"
        class_type="object",
        domain_state={"symbol": symbol, "color": color, "square": square},
        actions_allowed=["move"],
        recognition_confidence=1.0,
        state="KNOWN",
    )
```

For a physical domain (AV/terrain), add `space` and `kinematics`:

```python
obj = Object(
    id="veh_1",
    class_name="vehicle",
    class_type="object",
    domain_state={"color": "red", "speed_limit": 30.0},
    space={"position": [10.0, 20.0]},
    kinematics={"velocity": [5.0, 0.0]},
    actions_allowed=["move", "rotate", "stop", "mode_switch"],
)
```

## Step 2 — Write the reader (`reader.py`)

Subclass `PerceptionPlugin` (`core.reader`). Implement `read(raw_input,
context) -> PerceptionResult`. The reader never mutates the world or book;
it only produces objects.

Required class attributes: `name`, `version`, `modalities`,
`supported_domains`.

```python
from core.reader import PerceptionPlugin, PerceptionResult
from core.object import Object
import time

class MyReader(PerceptionPlugin):
    name = "my_reader"
    version = "1.0"
    modalities = ["array", "text"]
    supported_domains = ["mydomain"]

    def read(self, raw_input, context):
        errors = []
        degraded = False
        # parse raw_input -> list of Object
        objects = [...]
        return PerceptionResult(
            frame_id="frame_0",
            timestamp=time.time(),
            objects=objects,
            degraded=degraded,
            errors=errors,
        )
```

## Step 3 — Write actions (`actions.py`)

Implement `generate_candidates(world, agent_id) -> list[dict]` and
`apply_candidate(world, candidate) -> None`.

- `generate_candidates` enumerates every action the side to move could take,
  applying static precondition pruning (don't generate wall collisions, own
  captures, out-of-bounds moves).
- `apply_candidate` mutates a Thought Copy only (the engine passes copies,
  never the real world).

Each candidate dict needs at least: `action_id`, `action` (schema name),
`agent_id`, `parameters` (domain-specific).

Example (maze):

```python
def generate_candidates(world, agent_id):
    ar, ac = agent_position(world)
    candidates = []
    for direction, (dr, dc) in DIRECTIONS.items():
        nr, nc = ar + dr, ac + dc
        if is_wall(world, (nr, nc)) or out_of_bounds(world, (nr, nc)):
            continue   # static precondition pruning
        candidates.append({
            "action_id": f"move_{direction}",
            "action": f"move_{direction}",
            "agent_id": agent_id,
            "parameters": {
                "from_square": f"{ar},{ac}",
                "to_square": f"{nr},{nc}",
                "direction": direction,
            },
        })
    candidates.append({
        "action_id": "stop",
        "action": "stop",
        "agent_id": agent_id,
        "parameters": {"from_square": f"{ar},{ac}", "to_square": f"{ar},{ac}",
                       "direction": "stop"},
    })
    return candidates
```

## Step 4 — Write constraints (`constraints.py`)

Create a `CONSTRAINTS` list of `Constraint` records (`core.constraint`) and
`evaluate_candidate(projected, candidate, mode) -> dict`.

Hard constraints (violation > 0 → candidate infeasible): e.g. king safety,
wall collision, no own capture.
Soft constraints (weighted cost): e.g. material balance, distance to exit,
step cost.

Return dict with keys: `feasible`, `hard_violations`, `soft_violations`,
`total_violation`, `cost`, `cost_breakdown`.

Example (maze):

```python
from core.constraint import Constraint

CONSTRAINTS = [
    Constraint(id="c_wall_collision", category="legality",
               weight=1.0, hard=True,
               description="moving into a wall or out of bounds is infeasible"),
    Constraint(id="c_distance_to_exit", category="navigation",
               weight=0.7, hard=False,
               description="true shortest-path distance to exit increases cost"),
    Constraint(id="c_step_cost", category="navigation",
               weight=0.3, hard=False,
               description="every step has a small cost"),
]

def evaluate_candidate(projected, candidate, mode):
    hard = []
    soft = []
    cost = 0.0
    # ... evaluate ...
    return {
        "feasible": len(hard) == 0,
        "hard_violations": hard,
        "soft_violations": soft,
        "total_violation": ...,
        "cost": ...,
        "cost_breakdown": {...},
    }
```

## Step 5 — Write modes (`modes.py`)

Create a `MODES` dict mapping mode id → `Mode` record (`core.mode`), plus
`fallback_modes(current_mode) -> list[str]`.

A `Mode` needs: `id`, `domain`, `active_object_classes`, `action_schemas`,
`constraints`, `fail_safe`, `allowed_transitions`.

Single-mode domains (chess, maze, tictactoe) have one mode with no
transitions. Multi-mode domains (AV: normal/cautious/emergency_stop) define
transitions.

Example:

```python
from core.mode import Mode

MODES = {
    "normal": Mode(
        id="normal", domain="mydomain",
        active_object_classes=["agent", "wall"],
        action_schemas=["move_up", "move_down", "move_left", "move_right", "stop"],
        constraints=["c_wall_collision", "c_distance_to_exit", "c_step_cost"],
        fail_safe="freeze_at_position",
        allowed_transitions=[],
    ),
}

def fallback_modes(current_mode):
    return [current_mode]
```

## Step 6 — Write the fail-safe (`fail_safe.py`)

Implement the hook the engine calls when no feasible candidate exists in any
mode. Returns a dict describing the outcome.

Example (chess):

```python
def game_over(world):
    ctx = world.context or {}
    board = ctx.get("board")
    if board is None:
        return {"invoked": True, "result": "no_board"}
    if is_checkmate(board, ctx.get("side_to_move", "white")):
        return {"invoked": True, "result": "checkmate", "winner": "black"}
    if is_stalemate(board, ctx.get("side_to_move", "white")):
        return {"invoked": True, "result": "stalemate"}
    return {"invoked": True, "result": "no_legal_move"}
```

Example (maze):

```python
def freeze_at_position(world):
    ctx = world.context or {}
    agent_pos = ctx.get("agent_pos", "unknown")
    return {
        "invoked": True,
        "hook": "freeze_at_position",
        "result": "frozen",
        "message": f"freeze at position {agent_pos}; no feasible move",
        "agent_pos": agent_pos,
    }
```

## Step 7 — Write the profile (`config.py`)

Subclass `DomainProfile` (`core.profile`). Set: `name`, `state_schema`,
`state_space`, `time_kind`, `signature_channels`, `action_schemas`,
`conflict_rules`, `modes`, `constraints`, `fail_safe`, `configuration`.

Implement hooks: `make_book`, `make_world`, `generate_candidates`,
`apply_candidate`, `evaluate_candidate`, `find_at_risk`, `fallback_modes`,
`invoke_fail_safe`, plus any of `active_agent_ids`, `predict_agent_action`,
`is_terminal`, `constraint_is_hard`, `conflict_is_hard`,
`goal_deadline_exceeded`, `canonical_state`.

Create module-level `PROFILE = YourProfile()`.

Example (minimal):

```python
from core.book import ObjectBook, Concept
from core.copy import WorldState
from core.goal import Goal
from core.mode import Mode
from core.profile import ActionSchema, DomainProfile
from core.constraint import Constraint

def make_book():
    return ObjectBook([
        Concept(name="agent", class_type="agent", allowed_actions=["move"]),
        Concept(name="wall", class_type="object", allowed_actions=[]),
    ])

def make_world():
    reader = MyReader()
    result = reader.read(None, {})
    objects = {obj.id: obj for obj in result.objects}
    return WorldState(
        world_id="world_0", step=0, time_step=1.0,
        domain="mydomain", time_model="discrete", mode="normal",
        objects=objects, goals=[Goal(id="g1", description="reach exit")],
        constraints=list(CONSTRAINTS),
    )

class MyProfile(DomainProfile):
    def __init__(self):
        super().__init__(
            name="mydomain",
            state_schema={"fields": ["symbol", "position"]},
            state_space="grid",
            time_kind="discrete",
            action_schemas=[
                ActionSchema(name="move", primitive="move",
                             parameters={"from": "Coord", "to": "Coord"},
                             supported_domains=["mydomain"]),
            ],
            modes=MODES,
            constraints=list(CONSTRAINTS),
            fail_safe="freeze_at_position",
            configuration={"unknown_policy": "strict"},
        )

    def make_book(self):
        return make_book()

    def make_world(self):
        return make_world()

    def generate_candidates(self, world, agent_id):
        return generate_candidates(world, agent_id)

    def apply_candidate(self, world, candidate):
        apply_candidate(world, candidate)

    def evaluate_candidate(self, projected, candidate, mode):
        return evaluate_candidate(projected, candidate, mode)

    def invoke_fail_safe(self, world):
        return freeze_at_position(world)

    def fallback_modes(self, current_mode):
        return fallback_modes(current_mode)

PROFILE = MyProfile()
```

## Step 8 — Wire `__init__.py`

Re-export `PROFILE`, profile class, reader, `make_book`, `make_world`, and
key helpers so other code can `from domains.<name> import ...`.

Example:

```python
from domains.mydomain.config import PROFILE, MyProfile, make_book, make_world
from domains.mydomain.reader import MyReader

__all__ = ["PROFILE", "MyProfile", "MyReader", "make_book", "make_world"]
```

## Step 9 — Test

Add `tests/domains/test_<name>.py`. Cover: reader output, candidate
generation, constraint evaluation, mode selection, fail-safe invocation, and
that the real world is never mutated by projection.

Run:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest discover -s tests -t .
```

## Concrete example: scheduling (already on this branch)

`domains/scheduling/` is the simplest complete domain on `hardening` and is
a good template:

- `objects.py`: `OBJECT_CLASSES` (job, resource concepts), `build_objects`
- `reader.py`: `SchedulingReader` turns a job table into objects
- `actions.py`: `generate_candidates` / `apply_candidate` (reassign jobs)
- `constraints.py`: `CONSTRAINTS` (deadline, availability, conflict)
- `conflict_rules.py`: domain-registered conflict predicates
- `modes.py`: `MODES` (normal, recovery) + `fallback_modes`
- `fail_safe.py`: `freeze_schedule`
- `config.py`: `SchedulingProfile`, `make_book`, `make_world`, `PROFILE`

`main.py` runs two scenarios through `ThoughtEngine` and prints traces.

## Domain checklist

Before considering a domain done:

- [ ] `objects.py` defines `Concept`s and `Object` factories
- [ ] `reader.py` subclasses `PerceptionPlugin` with required attributes
- [ ] `actions.py` implements `generate_candidates` + `apply_candidate`
- [ ] `constraints.py` defines `CONSTRAINTS` + `evaluate_candidate`
- [ ] `modes.py` defines `MODES` + `fallback_modes`
- [ ] `fail_safe.py` implements the fail-safe hook
- [ ] `config.py` subclasses `DomainProfile`, sets all fields, exposes `PROFILE`
- [ ] `__init__.py` re-exports the public API
- [ ] `tests/domains/test_<name>.py` exists and passes
- [ ] No neural nets, LLMs, minimax, opening books, or tablebases anywhere
- [ ] Domain-physics ordering: space → connectivity → goal → rules

## Advanced: Multi-agent prediction and intentions

For domains with multiple independent actors (chess opponent, AV pedestrians,
scheduling competing jobs), the engine needs to predict what other agents will
do during Thought Copy projection. Implement these hooks on your profile:

### `predict_agent_action`

```python
def predict_agent_action(self, world, agent_id) -> dict[str, Any] | None
```

Called by the engine during projection to determine what `agent_id` will do
next. Return an action dict (same shape as a candidate: `action_id`, `action`,
`parameters`, `agent_id`), or `None` if no prediction is available.

Implementation approaches (all classical, no learning):

1. **Memory lookup** — Use `memory.predict_action(agent_id, state_hash)` to
   look up the most frequent past action for this world state hash.
2. **Domain heuristic** — Hard-coded rules (e.g. "opponent captures if able",
   "pedestrian crosses if crosswalk is clear").
3. **Fallback predictor** — A supplied callable that returns a default action.

Example (chess opponent reply):

```python
def predict_agent_action(self, world, agent_id):
    # Predict opponent's most likely reply based on memory patterns.
    state_hash = state_hash(world, self)  # from core.signature
    predicted = self.memory.predict_action(agent_id, state_hash)
    if predicted is None:
        # Fallback: no prediction, engine proceeds without opponent reply.
        return None
    return {
        "action_id": f"predicted_{predicted}",
        "action": predicted,
        "agent_id": agent_id,
        "parameters": {},
    }
```

### `derive_intentions`

```python
def derive_intentions(...) -> list[dict]
```

Derive predicted intentions from agent observations. Called during candidate
evaluation to understand what other agents are trying to do. Returns a list of
intention dicts, one per tracked agent, with keys like `agent_id`, `intent`,
`confidence`.

### `active_agent_ids`

```python
def active_agent_ids(self, world) -> list[str]
```

Return the agent IDs that act on the next projection step. Turn-based domains
return the side to move; simultaneous domains return all acting agents.

Example:

```python
def active_agent_ids(self, world):
    ctx = world.context or {}
    side = ctx.get("side_to_move", "white")
    return ["agent_" + side]
```

---

## Advanced: Conflict rule registration

Conflicts are detected by `ConflictResolver` (in `core/copy.py`) during
candidate projection. Each domain registers its own conflict predicates through
`DomainProfile.conflict_rules`.

A conflict rule is a predicate `(world, candidate_a, candidate_b) -> bool`
that returns `True` when two projected actions conflict (e.g. two jobs on the
same resource at the same time, two pieces moving to the same square).

### Registering conflict rules

```python
from core.copy import ConflictResolver

resolver = ConflictResolver()
resolver.register_rule("no_double_booking",
    lambda world, a, b: (
        a["parameters"]["resource"] == b["parameters"]["resource"]
        and a["parameters"]["start"] < b["parameters"]["start"] + b["parameters"]["duration"]
        and b["parameters"]["start"] < a["parameters"]["start"] + a["parameters"]["duration"]
    )
)
```

Or pass them via `DomainProfile.conflict_rules` as a list of dicts with
`name` and `predicate` keys — the engine registers them automatically in
`ThoughtEngine.__init__`.

### Conflict resolution flow

1. Engine projects candidate A on a Thought Copy.
2. `ConflictResolver.resolve(world, candidate, agent_id)` runs all registered
   rules.
3. Any hard conflict → candidate marked infeasible with the conflict reason
   recorded in the trace.
4. Soft conflicts → confidence penalty applied.

Hardening caps: `MAX_CONFLICT_RULES = 4096`, `MAX_CONFLICT_EVENTS = 1024`.

---

## Advanced: Canonical state and hashing

`canonical_state(state)` converts an object's `domain_state` into a
deterministic, JSON-compatible representation used for state hashing and
change detection.

```python
def canonical_state(self, state: dict[str, Any]) -> Any
```

The default implementation:
1. Picks only the fields listed in `state_schema["fields"]` (if present).
2. Removes keys in `state_schema["exclude"]` (if present).
3. Runs `canonicalize_value()` which sorts dict keys, normalizes floats
   (NaN → "NaN", ±Infinity → "Infinity"/"-Infinity", 0.0 → 0.0), and
   converts sets/bytes to sortable forms.

Implement `canonical_state` when your domain needs custom canonicalization
beyond field filtering.

`canonicalize_value` is the lower-level helper — use it directly if you need
to canonicalize arbitrary values outside the `domain_state` context.

---

## Advanced: Context facts

Context facts are external inputs (weather, traffic light state, protest
zones) injected into the decision cycle before projection. Implement:

### `apply_context_fact`

```python
def apply_context_fact(self, world, fact: dict[str, Any]) -> bool
```

Apply a single incoming context fact to the world. Return `True` if applied,
`False` if ignored. Default returns `False`.

### `invoke_context_fact`

```python
def invoke_context_fact(self, world, fact: dict[str, Any]) -> bool
```

Invoke a context fact (trigger an immediate side effect, distinct from just
recording it). Default returns `False`.

### Context fact flow

1. `ThoughtEngine.decide(world, context_facts=[...])` receives facts.
2. `_apply_context_facts()` applies each fact on a Thought Copy only.
3. Affected objects are marked as context-changed.
4. Candidates touching affected objects are re-validated.
5. The real world is never mutated.

Example (traffic light change):

```python
def apply_context_fact(self, world, fact):
    if fact.get("type") == "traffic_light":
        light_id = fact["light_id"]
        new_state = fact["state"]
        if light_id in world.objects:
            world.objects[light_id].domain_state["state"] = new_state
            return True
    return False
```

---

## Advanced: Teacher predicates

`teacher_predicates` on `DomainProfile` defines the custom predicates
available to the one-shot teaching rule language (`core.teacher.compile_rule`).

```python
teacher_predicates={
    "near": my_near_predicate,
    "same_agent": my_same_agent_predicate,
}
```

Predicates are `Predicate(name, args)` nodes parsed from rule text and
evaluated by `_evaluate_predicate` in `core/teacher.py`. Built-in predicates
include: `object_is`, `has_property`, `has_color`, `color_of`, `material`,
`material_of`, `has_colors`, `size_is`, `position_is`, `agent_is`, `near`,
`attached_to`, `same_agent`.

When writing custom predicates, they receive `(predicate, obj, book, world)`
and must return `bool`. Validation reports line/column locations on errors.

Hardening limits: `MAX_PREDICATES_PER_RULE = 256`, `MAX_RULE_CHARS = 65536`,
`MAX_PREDICATE_ARGS = 64`, `MAX_RULES_PER_CONCEPT = 1024`,
`MAX_ACTIONS_PER_RULE = 256`.

---

## Complete end-to-end example: a minimal grid domain

Here is a complete, runnable domain that moves an agent on a 5×5 grid to a
goal cell, avoiding walls:

### `domains/gridworld/objects.py`

```python
from core.book import Concept
from core.object import Object

WALL = "#"
EMPTY = "."
AGENT = "A"
GOAL = "G"

OBJECT_CLASSES = [
    Concept(name="wall", class_type="object", allowed_actions=[]),
    Concept(name="agent", class_type="agent",
            allowed_actions=["move_up", "move_down", "move_left",
                             "move_right", "stop"]),
    Concept(name="goal", class_type="context_fact", allowed_actions=[]),
]

def make_agent_object(agent_id, row, col):
    return Object(
        id=agent_id,
        class_name="agent",
        class_type="agent",
        agent_id=agent_id,
        domain_state={"symbol": "A", "row": row, "col": col},
        actions_allowed=["move_up", "move_down", "move_left",
                         "move_right", "stop"],
        recognition_confidence=1.0,
        state="KNOWN",
    )
```

### `domains/gridworld/reader.py`

```python
from core.reader import PerceptionPlugin, PerceptionResult
from core.object import Object
from .objects import OBJECT_CLASSES, WALL, AGENT, GOAL

class GridReader(PerceptionPlugin):
    name = "grid_reader"
    version = "1.0"
    modalities = ["array", "text"]
    supported_domains = ["gridworld"]

    def read(self, raw_input, context):
        grid = raw_input if raw_input is not None else DEFAULT_GRID
        objects = []
        for r, row in enumerate(grid):
            for c, cell in enumerate(row):
                if cell == WALL:
                    objects.append(Object(
                        id=f"wall_{r}_{c}", class_name="wall",
                        class_type="object",
                        domain_state={"symbol": "#", "row": r, "col": c},
                    ))
                elif cell == AGENT:
                    objects.append(Object(
                        id="agent_0", class_name="agent",
                        class_type="agent", agent_id="agent_0",
                        domain_state={"symbol": "A", "row": r, "col": c},
                        actions_allowed=["move_up", "move_down",
                                         "move_left", "move_right",
                                         "stop"],
                    ))
                elif cell == GOAL:
                    objects.append(Object(
                        id="goal_0", class_name="goal",
                        class_type="context_fact",
                        domain_state={"symbol": "G", "row": r, "col": c},
                    ))
        return PerceptionResult(
            frame_id="grid_frame", timestamp=0.0,
            objects=objects, degraded=False, errors=[],
        )
```

### `domains/gridworld/actions.py`

```python
DIRECTIONS = {"up": (-1, 0), "down": (1, 0),
              "left": (0, -1), "right": (0, 1)}

def generate_candidates(world, agent_id):
    # Find agent position
    agent_pos = None
    for obj in world.objects.values():
        if obj.class_name == "agent":
            ds = obj.domain_state
            agent_pos = (ds["row"], ds["col"])
            break
    if agent_pos is None:
        return []

    ar, ac = agent_pos
    ctx = world.context or {}
    grid = ctx.get("grid", [])
    candidates = []

    for direction, (dr, dc) in DIRECTIONS.items():
        nr, nc = ar + dr, ac + dc
        if (nr < 0 or nr >= len(grid) or
            nc < 0 or nc >= len(grid[nr]) or
            grid[nr][nc] == "#"):
            continue
        candidates.append({
            "action_id": f"move_{direction}",
            "action": f"move_{direction}",
            "agent_id": agent_id,
            "parameters": {
                "from_row": ar, "from_col": ac,
                "to_row": nr, "to_col": nc,
                "direction": direction,
            },
        })
    candidates.append({
        "action_id": "stop",
        "action": "stop",
        "agent_id": agent_id,
        "parameters": {"from_row": ar, "from_col": ac,
                       "to_row": ar, "to_col": ac, "direction": "stop"},
    })
    return candidates

def apply_candidate(world, candidate):
    for obj in world.objects.values():
        if obj.class_name == "agent":
            p = candidate["parameters"]
            obj.domain_state["row"] = p["to_row"]
            obj.domain_state["col"] = p["to_col"]
            ctx = world.context or {}
            ctx["agent_pos"] = (p["to_row"], p["to_col"])
            break
```

### `domains/gridworld/constraints.py`

```python
from core.constraint import Constraint

CONSTRAINTS = [
    Constraint(id="c_in_bounds", category="legality",
               weight=1.0, hard=True,
               description="agent must stay in bounds"),
    Constraint(id="c_reach_goal", category="navigation",
               weight=0.7, hard=False,
               description="closer to goal reduces cost"),
    Constraint(id="c_step_cost", category="navigation",
               weight=0.3, hard=False,
               description="every step has a small cost"),
]

def evaluate_candidate(projected, candidate, mode):
    ctx = projected.context or {}
    grid = ctx.get("grid", [])
    agent_pos = ctx.get("agent_pos")
    goal_pos = ctx.get("goal_pos")

    hard = []
    soft = []
    cost = 0.0

    # Hard: bounds check
    if agent_pos is not None:
        r, c = agent_pos
        if (r < 0 or r >= len(grid) or
            c < 0 or c >= len(grid[r]) or
            grid[r][c] == "#"):
            hard.append("legality: out of bounds or wall")

    # Soft: distance to goal
    if agent_pos is not None and goal_pos is not None:
        dist = abs(agent_pos[0] - goal_pos[0]) + abs(agent_pos[1] - goal_pos[1])
        max_dist = len(grid) + len(grid[0]) if grid else 1
        dist_cost = min(1.0, dist / max_dist)
        cost += dist_cost * 0.7
        soft.append(f"navigation: distance to goal = {dist}")

    # Soft: step cost
    cost += 0.1 * 0.3
    soft.append("navigation: step cost")

    total_violation = 1.0 if hard else 0.0
    return {
        "feasible": len(hard) == 0,
        "hard_violations": hard,
        "soft_violations": soft,
        "total_violation": total_violation,
        "cost": round(cost, 6),
        "cost_breakdown": {
            "distance_to_goal": round(dist_cost * 0.7, 6) if 'dist_cost' in dir() else 0.0,
            "step_cost": round(0.03, 6),
        },
    }
```

### `domains/gridworld/modes.py`

```python
from core.mode import Mode

MODES = {
    "normal": Mode(
        id="normal", domain="gridworld",
        active_object_classes=["agent", "wall", "goal"],
        action_schemas=["move_up", "move_down", "move_left",
                         "move_right", "stop"],
        constraints=["c_in_bounds", "c_reach_goal", "c_step_cost"],
        fail_safe="stop_at_position",
        allowed_transitions=[],
    ),
}

def fallback_modes(current_mode):
    return [current_mode]
```

### `domains/gridworld/fail_safe.py`

```python
def stop_at_position(world):
    ctx = world.context or {}
    agent_pos = ctx.get("agent_pos", "unknown")
    return {
        "invoked": True,
        "hook": "stop_at_position",
        "result": "stopped",
        "message": f"stop at {agent_pos}; no feasible move",
        "agent_pos": agent_pos,
    }
```

### `domains/gridworld/config.py`

```python
from core.book import ObjectBook, Concept
from core.copy import WorldState
from core.goal import Goal
from core.profile import ActionSchema, DomainProfile
from core.constraint import Constraint
from .objects import OBJECT_CLASSES
from .reader import GridReader
from .actions import generate_candidates, apply_candidate
from .constraints import CONSTRAINTS, evaluate_candidate
from .modes import MODES, fallback_modes
from .fail_safe import stop_at_position

def make_book():
    return ObjectBook(list(OBJECT_CLASSES))

def make_world(grid=None):
    reader = GridReader()
    result = reader.read(grid if grid is not None else None, {})
    objects = {obj.id: obj for obj in result.objects}
    # Find goal position
    goal_pos = None
    for obj in objects.values():
        if obj.class_name == "goal":
            ds = obj.domain_state
            goal_pos = (ds["row"], ds["col"])
            break
    return WorldState(
        world_id="grid_0", step=0, time_step=1.0,
        domain="gridworld", time_model="discrete", mode="normal",
        objects=objects,
        goals=[Goal(id="goal_reach", description="reach the goal cell",
                    mode="normal", created_by="domain",
                    success_condition="agent position equals goal position")],
        constraints=list(CONSTRAINTS),
        context={"grid": grid or DEFAULT_GRID,
                 "agent_pos": (1, 1),
                 "goal_pos": goal_pos},
    )

class GridProfile(DomainProfile):
    def __init__(self):
        super().__init__(
            name="gridworld",
            state_schema={"fields": ["symbol", "row", "col"]},
            state_space="grid",
            time_kind="discrete",
            action_schemas=[
                ActionSchema(name="move_up", primitive="move",
                             parameters={"from_row": "Int", "to_row": "Int",
                                         "from_col": "Int", "to_col": "Int",
                                         "direction": "Direction"},
                             supported_domains=["gridworld"]),
                ActionSchema(name="move_down", primitive="move",
                             parameters={"from_row": "Int", "to_row": "Int",
                                         "from_col": "Int", "to_col": "Int",
                                         "direction": "Direction"},
                             supported_domains=["gridworld"]),
                ActionSchema(name="move_left", primitive="move",
                             parameters={"from_row": "Int", "to_row": "Int",
                                         "from_col": "Int", "to_col": "Int",
                                         "direction": "Direction"},
                             supported_domains=["gridworld"]),
                ActionSchema(name="move_right", primitive="move",
                             parameters={"from_row": "Int", "to_row": "Int",
                                         "from_col": "Int", "to_col": "Int",
                                         "direction": "Direction"},
                             supported_domains=["gridworld"]),
                ActionSchema(name="stop", primitive="stop",
                             parameters={"from_row": "Int", "to_row": "Int",
                                         "from_col": "Int", "to_col": "Int",
                                         "direction": "Direction"},
                             supported_domains=["gridworld"]),
            ],
            modes=MODES,
            constraints=list(CONSTRAINTS),
            fail_safe="stop_at_position",
            configuration={"unknown_policy": "strict"},
        )

    def make_book(self):
        return make_book()

    def make_world(self, grid=None):
        return make_world(grid)

    def generate_candidates(self, world, agent_id):
        return generate_candidates(world, agent_id)

    def apply_candidate(self, world, candidate):
        apply_candidate(world, candidate)

    def evaluate_candidate(self, projected, candidate, mode):
        return evaluate_candidate(projected, candidate, mode)

    def invoke_fail_safe(self, world):
        return stop_at_position(world)

    def fallback_modes(self, current_mode):
        return fallback_modes(current_mode)

PROFILE = GridProfile()
```

### `domains/gridworld/__init__.py`

```python
from domains.gridworld.config import PROFILE, GridProfile, make_book, make_world
from domains.gridworld.reader import GridReader

__all__ = ["PROFILE", "GridProfile", "GridReader", "make_book", "make_world"]
```

### Running it

```python
from core.engine import ThoughtEngine, EngineConfig
from core.memory import MemorySystem
from domains.gridworld import PROFILE, make_world

world = make_world()
memory = MemorySystem()
engine = ThoughtEngine(PROFILE, memory, EngineConfig(horizon=2))
trace = engine.decide(world, trace_id="grid_0")
print(trace["selected"])
```

This domain follows all the rules: no neural networks, no search trees,
classical constraint evaluation, deterministic candidate ranking, and
explainable traces.


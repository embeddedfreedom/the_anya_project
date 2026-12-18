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

## Where to see examples

- Chess: `domains/chess/` (on this branch) — walkthrough in `05_chess_example.md`
- Maze: `domains/maze/` (on the `maze` branch) — walkthrough in `06_maze_example.md`
- Terrain: `demos/terrain_bucket_demo.py` (on the `terrain` branch) —
  walkthrough in `07_terrain_example.md`
- AV / Tic-Tac-Toe / Go / Scheduling: reference profiles on this branch.

> Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
> This program is free software: you can redistribute it and/or modify
> it under the terms of the GNU General Public License as published by
> the Free Software Foundation, either version 3 of the License, or
> (at your option) any later version.
# 04 — Building a Domain

Step-by-step guide to adding a new domain to ANYA. Assumes you have read
`01_introduction.md` and `02_architecture.md`. No AI knowledge required.

---

## The golden rule

Every domain plugs in through exactly one extension point: the
`DomainProfile` (`core/profile.py`). The core never imports a domain module.
All domain semantics enter through the profile's fields and hooks.

The domain-physics-before-rules ordering applies: describe **space →
connectivity → goal → rules**, in that order. Do not start by writing a
search or a policy.

---

## Forbidden approaches (never use these)

- Neural networks, LLMs, embeddings, gradient training
- Minimax / alpha-beta, transposition tables, iterative deepening
- Opening books, endgame tablebases, self-play tuned evaluation
- Learned / neural policies

All reasoning is classical, deterministic, and rule-based.

---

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

---

## Step 0 — Pick your domain's shape

Answer these questions before writing code:

1. **Space:** What is the world made of? (board squares, maze cells, road lanes)
2. **Connectivity:** How do things relate? (legal moves, adjacent cells, lanes)
3. **Goal:** What are we trying to achieve? (checkmate, reach the exit, win the game)
4. **Rules:** What may or may not be done? (no walls, no own pieces, no illegal moves)

---

## Step 1 — Define object classes (`objects.py`)

Create `Concept` records (from `core.book`) for each object type, plus factory
helpers that build `Object` records (from `core.object`).

Each object needs: `id`, `class_name`, `class_type`, `domain_state`,
`actions_allowed`. Optional: `space`, `kinematics`, `signature`, `agent_id`.

### Example 1: chess piece (symbolic domain)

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

### Example 2: AV vehicle (physical domain)

```python
from core.object import Object

def make_vehicle_object(vehicle_id, position, velocity, color="unknown"):
    return Object(
        id=vehicle_id,
        class_name="vehicle",
        class_type="object",
        agent_id=f"agent_{vehicle_id}",
        domain_state={"color": color, "speed_limit": 30.0},
        space={"position": tuple(position)},
        kinematics={"velocity": tuple(velocity)},
        actions_allowed=["move", "rotate", "stop", "mode_switch"],
        recognition_confidence=1.0,
        state="KNOWN",
    )
```

### Example 3: maze agent (grid domain)

```python
from core.object import Object

def make_agent_object(agent_id, row, col):
    return Object(
        id=agent_id,
        class_name="agent",
        class_type="agent",
        agent_id=agent_id,
        domain_state={"symbol": "A", "row": row, "col": col},
        actions_allowed=["move_up", "move_down", "move_left", "move_right", "stop"],
        recognition_confidence=1.0,
        state="KNOWN",
    )
```

### Concept records

Each object type also needs a `Concept` in the Object Book:

```python
from core.book import Concept

pawn_concept = Concept(
    name="white_pawn",
    version=1,
    status="active",
    source="human_taught",
    class_type="object",
    signature_templates={},       # Chess uses symbolic recognition
    signature_valid={},
    signature_weights={},
    distance_threshold=0.3,
    min_confidence=0.5,
    properties={"symbol": "P", "color": "white", "value": 100},
    allowed_actions=["move"],
    human_rule=None,
    recognizer_spec=None,
)
```

---

## Step 2 — Write the reader (`reader.py`)

Subclass `PerceptionPlugin` (`core.reader`). Implement `read(raw_input,
context) -> PerceptionResult`. The reader never mutates the world or book;
it only produces objects.

Required class attributes: `name`, `version`, `modalities`,
`supported_domains`.

### Example 1: chess reader (FEN input)

```python
from core.reader import PerceptionPlugin, PerceptionResult
from core.object import Object
import time

class ChessReader(PerceptionPlugin):
    name = "chess_reader"
    version = "1.0"
    modalities = ["fen", "array"]
    supported_domains = ["chess"]

    def read(self, raw_input, context):
        errors = []
        degraded = False
        # Parse FEN -> list of Object
        objects = parse_fen_to_objects(raw_input, errors)
        return PerceptionResult(
            frame_id="chess_frame",
            timestamp=time.time(),
            objects=objects,
            degraded=degraded,
            errors=errors,
        )
```

### Example 2: maze reader (array input)

```python
from core.reader import PerceptionPlugin, PerceptionResult
from core.object import Object

class MazeReader(PerceptionPlugin):
    name = "maze_reader"
    version = "1.0"
    modalities = ["array", "text"]
    supported_domains = ["maze"]

    def read(self, raw_input, context):
        errors = []
        degraded = False
        # Parse maze array -> list of Object (walls, agent, exit)
        objects = parse_maze_to_objects(raw_input, errors)
        return PerceptionResult(
            frame_id="maze_frame",
            timestamp=time.time(),
            objects=objects,
            degraded=degraded,
            errors=errors,
        )
```

### Reader contract

| Attribute | Required | Description |
|-----------|----------|-------------|
| `name` | Yes | Unique plugin identifier |
| `version` | Yes | Version string (e.g. `"1.0"`) |
| `modalities` | Yes | Input types accepted (e.g. `["fen", "array"]`) |
| `supported_domains` | Yes | Domains this plugin serves (e.g. `["chess"]`) |

`ReaderRegistry` validates plugins against these attributes, counts
consecutive failures, and raises `FailSafeRequired` after three consecutive
degraded/failed frames.

---

## Step 3 — Write actions (`actions.py`)

Implement `generate_candidates(world, agent_id) -> list[dict]` and
`apply_candidate(world, candidate) -> None`.

### `generate_candidates`

Enumerates every action the side to move could take, applying static
precondition pruning (don't generate wall collisions, own captures,
out-of-bounds moves).

Each candidate dict needs at least: `action_id`, `action` (schema name),
`agent_id`, `parameters` (domain-specific).

### Example: maze candidate generation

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

### `apply_candidate`

Mutates a Thought Copy only (the engine passes copies, never the real world).

### Example: maze apply

```python
def apply_candidate(world, candidate):
    obj = agent_object(world)
    p = candidate["parameters"]
    obj.domain_state["row"] = p["to_row"]
    obj.domain_state["col"] = p["to_col"]
    obj.domain_state["position"] = [p["to_row"], p["to_col"]]
    obj.space = {"position": [p["to_row"], p["to_col"]]}
    ctx = world.context or {}
    ctx["agent_pos"] = (p["to_row"], p["to_col"])
```

---

## Step 4 — Write constraints (`constraints.py`)

Create a `CONSTRAINTS` list of `Constraint` records (`core.constraint`) and
`evaluate_candidate(projected, candidate, mode) -> dict`.

Hard constraints (violation > 0 → candidate infeasible): e.g. king safety,
wall collision, no own capture.
Soft constraints (weighted cost): e.g. material balance, distance to exit,
step cost.

Return dict with keys: `feasible`, `hard_violations`, `soft_violations`,
`total_violation`, `cost`, `cost_breakdown`.

### Example: maze constraints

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
    # ... evaluate against projected world ...
    return {
        "feasible": len(hard) == 0,
        "hard_violations": hard,
        "soft_violations": soft,
        "total_violation": ...,
        "cost": ...,
        "cost_breakdown": {...},
    }
```

### Constraint fields

| Field | Meaning |
|-------|---------|
| `id` | Unique constraint ID (e.g. `"c_king_safety"`) |
| `category` | Constraint category (e.g. `"legality"`, `"navigation"`) |
| `weight` | Weight for soft constraint cost calculation |
| `hard` | True = filters candidate, False = adds cost |
| `enabled` | Whether constraint is active |
| `source` | Where constraint comes from (e.g. `"domain"`) |
| `description` | Human-readable description |
| `applies_to` | Filter: which candidates this applies to |

---

## Step 5 — Write modes (`modes.py`)

Create a `MODES` dict mapping mode id → `Mode` record (`core.mode`), plus
`fallback_modes(current_mode) -> list[str]`.

A `Mode` needs: `id`, `domain`, `active_object_classes`, `action_schemas`,
`constraints`, `fail_safe`, `allowed_transitions`.

### Example: single-mode domain (chess, maze)

```python
from core.mode import Mode

MODES = {
    "normal": Mode(
        id="normal", domain="mydomain",
        active_object_classes=["agent", "wall"],
        action_schemas=["move_up", "move_down", "move_left",
                         "move_right", "stop"],
        constraints=["c_wall_collision", "c_distance_to_exit", "c_step_cost"],
        fail_safe="freeze_at_position",
        allowed_transitions=[],
    ),
}

def fallback_modes(current_mode):
    return [current_mode]
```

### Example: multi-mode domain (AV)

```python
MODES = {
    "normal": Mode(
        id="normal", domain="av",
        active_object_classes=["vehicle", "pedestrian", "traffic_light"],
        action_schemas=["move", "rotate", "stop", "mode_switch"],
        constraints=["c_collision_avoidance", "c_speed_limit", "c_traffic_light"],
        fail_safe="controlled_stop",
        allowed_transitions=["cautious"],
    ),
    "cautious": Mode(
        id="cautious", domain="av",
        active_object_classes=["vehicle", "pedestrian", "traffic_light"],
        action_schemas=["move", "rotate", "stop", "mode_switch"],
        constraints=["c_collision_avoidance", "c_speed_limit", "c_traffic_light", "c_safe_distance"],
        fail_safe="controlled_stop",
        allowed_transitions=["normal", "emergency_stop"],
    ),
    "emergency_stop": Mode(
        id="emergency_stop", domain="av",
        active_object_classes=["vehicle"],
        action_schemas=["stop"],
        constraints=["c_controlled_stop"],
        fail_safe="controlled_stop",
        allowed_transitions=["normal"],
    ),
}

def fallback_modes(current_mode):
    if current_mode == "normal":
        return ["normal", "cautious", "emergency_stop"]
    return [current_mode]
```

---

## Step 6 — Write the fail-safe (`fail_safe.py`)

Implement the hook the engine calls when no feasible candidate exists in any
mode. Returns a dict describing the outcome.

### Example: chess fail-safe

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

### Example: maze fail-safe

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

### Fail-safe return dict

| Key | Meaning |
|-----|---------|
| `invoked` | Always `True` |
| `hook` | Name of the fail-safe hook |
| `result` | Outcome (e.g. `"checkmate"`, `"stalemate"`, `"frozen"`) |
| `message` | Human-readable description |
| `reason` | Why fail-safe was invoked |
| Other | Domain-specific fields |

---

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

### Complete example: minimal grid domain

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

---

## Step 8 — Wire `__init__.py`

Re-export `PROFILE`, profile class, reader, `make_book`, `make_world`, and
key helpers so other code can `from domains.<name> import ...`.

### Example

```python
from domains.mydomain.config import PROFILE, MyProfile, make_book, make_world
from domains.mydomain.reader import MyReader

__all__ = ["PROFILE", "MyProfile", "MyReader", "make_book", "make_world"]
```

---

## Step 9 — Test

Add `tests/domains/test_<name>.py`. Cover: reader output, candidate
generation, constraint evaluation, mode selection, fail-safe invocation, and
that the real world is never mutated by projection.

Run:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest discover -s tests -t .
```

---

## Wiring the loop (caller responsibilities)

`ThoughtEngine.decide()` operates on a `WorldState`; it does not own
perception, tracking, or real-world advancement. A live domain loop wires the
blocks in this order:

```python
perception = registry.read(domain, raw_frame, context={...}, modality=...)

# 1. Classify detections BEFORE tracking so tracks store recognised labels.
for obj in perception.objects:
    result = book.classify(
        obj, memory=memory, domain=domain, episode_id=perception.frame_id
    )
    # apply result: class_name, state, recognition_confidence, actions_allowed

tracked = tracker.update(perception.objects, perception.timestamp)

# 2. Put tracked objects into the world; record unknowns by tracked id.
world.objects = {obj.id: obj for obj in tracked}
for obj in tracked:
    if obj.state == "UNKNOWN":
        memory.add_to_bucket({
            "id": obj.id,
            "signature": obj.signature,
            "domain_state": obj.domain_state,
            "timestamp": perception.timestamp,
        })

trace = engine.decide(world, profile, trace_id=f"tick_{tick}")

# 3. Apply the selected action yourself, advance other agents and time,
#    update time-varying facts, then render the next raw frame.
profile.apply_candidate(world, selected_action)
```

Caller rules that are easy to miss:

- **Classify before `Tracker.update()`.** The tracker stores deep copies of
  the objects it receives. Classifying afterwards leaves those stored copies
  unlabeled, and re-acquisition compares unlabeled signatures.
- **Feed UnknownBucket with stable tracked ids.** Using per-frame raw
  detection ids creates duplicate bucket observations for one physical
  object.
- **The caller owns real-world advancement.** `decide()` projects on Thought
  Copies and does not mutate the input `WorldState`, move other agents, update
  `world.step` or `world.timestamp`, or run the next perception frame.
- **Budget is engine config.** Pass `EngineConfig(budget_ms=...)`. A
  `budget_ms` key in `DomainProfile.configuration` is not read by the engine.
- **Keep unknowns.** Unknown objects remain in `trace["unknown_objects"]`
  and the UnknownBucket; do not drop them from the world view.

See `demos/corridor_pipeline_demo.py` for a complete steppable loop with five
selectable presets: `baseline` (red/green signal + unknown debris),
`intersection` (ego green, cross traffic red-light runner; ego yields and
resumes),
`blocked_lane` (stationary blocker stops traffic, pulls clear, resumes),
`overtaking` (two-lane road; changes lane, passes a slower lead, returns),
and `unavoidable` (obstacle inside the collision margin; controlled-stop
fail-safe). Reachable presets run until the ego reaches its destination
(x=80m) rather than stopping at a fixed tick count; otherwise the scenario
ends on fail-safe or the safety tick cap. See
`demos/visualize_corridor.py` for a live PySide6 + pygame view with a scenario
selector, and `demos/visualize_av_deduction.py` for a live AV intersection
scene with deductive concept chain evaluation (APPROACHES ∧ BLOCKS → STOPS_AT).
See `tests/test_e2e_pipeline.py` for the integration assertions.
For the complete world-building walkthrough, tick-by-tick loop, scenario
timeline, visualiser mapping, and extension guide, see
[`17_corridor_demo.md`](17_corridor_demo.md).

Signal precedence clause for the corridor fixture:

- A signal with `controls="ego"` or `controls="all"` governs ANYA. While it
  is red, moving forward is a hard safety violation: ANYA must stop and must
  not proceed, even if crossing traffic is running its own red light.
- A signal with `controls="cross"` is context for other traffic only and
  must never apply or relax the ego red-light constraint. A red-light runner
  adds a defensive yield rule at the intersection; it does not give ANYA
  permission to proceed on its own red signal.
- Current preset coverage: `intersection` exercises ego green with a
  red-running cross vehicle. If a preset adds ego red while cross traffic
  also runs red, the red-light check must be anchored to ANYA's approach /
  stop line, not the roadside signal pole position.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/corridor_pipeline_demo.py --scenario overtaking
```

---

## Advanced: Multi-agent prediction and intentions

For domains with multiple independent actors (chess opponent, AV pedestrians),
implement these profile hooks:

### `predict_agent_action`

```python
def predict_agent_action(self, world, agent_id) -> dict[str, Any] | None
```

Return an action dict (same shape as a candidate), or `None` if no prediction
is available.

Implementation approaches (all classical):

1. **Memory lookup** — `memory.predict_action(agent_id, state_hash)`
2. **Domain heuristic** — Hard-coded rules
3. **Fallback predictor** — A supplied callable

### `active_agent_ids`

```python
def active_agent_ids(self, world) -> list[str]
```

Return agent IDs that act on the next projection step. Turn-based domains
return the side to move; simultaneous domains return all acting agents.

---

## Advanced: Conflict rule registration

Conflicts are detected by `ConflictResolver` during candidate projection.
Register predicates through `DomainProfile.conflict_rules`.

A conflict rule is `(world, candidate_a, candidate_b) -> bool`.

### Example

```python
resolver.register_rule("no_double_booking",
    lambda world, a, b: (
        a["parameters"]["resource"] == b["parameters"]["resource"]
        and a["parameters"]["start"] < b["parameters"]["start"] + b["parameters"]["duration"]
        and b["parameters"]["start"] < a["parameters"]["start"] + a["parameters"]["duration"]
    )
)
```

Hardening caps: `MAX_CONFLICT_RULES = 4096`, `MAX_CONFLICT_EVENTS = 1024`.

---

## Advanced: Canonical state and hashing

`canonical_state(state)` converts `domain_state` into a deterministic,
JSON-compatible representation used for state hashing and change detection.
Use `canonicalize_value()` directly for arbitrary values.

---

## Advanced: Context facts

Implement `apply_context_fact(world, fact)` and `invoke_context_fact(world,
fact)` to inject external observations (traffic light changes, weather) before
the decision cycle. Applied on a Thought Copy only.

---

## Advanced: Teacher predicates

`teacher_predicates` on `DomainProfile` defines custom predicates available
to the one-shot teaching rule language. Built-in predicates include:
`object_is`, `has_property`, `has_color`, `color_of`, `material`,
`material_of`, `has_colors`, `size_is`, `position_is`, `agent_is`, `near`,
`attached_to`, `same_agent`.

Hardening limits: `MAX_PREDICATES_PER_RULE = 256`, `MAX_RULE_CHARS = 65536`,
`MAX_PREDICATE_ARGS = 64`, `MAX_RULES_PER_CONCEPT = 1024`,
`MAX_ACTIONS_PER_RULE = 256`.

---

## Complete end-to-end example: minimal grid domain

A 5×5 grid where an agent moves to a goal cell, avoiding walls:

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
        id=agent_id, class_name="agent", class_type="agent",
        agent_id=agent_id,
        domain_state={"symbol": "A", "row": row, "col": col},
        actions_allowed=["move_up", "move_down", "move_left",
                         "move_right", "stop"],
        recognition_confidence=1.0, state="KNOWN",
    )
```

### `domains/gridworld/config.py`

Complete `DomainProfile` with all hooks, `make_book`, `make_world`,
`generate_candidates`, `apply_candidate`, `evaluate_candidate`,
`find_at_risk`, `fallback_modes`, `invoke_fail_safe`.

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

---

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

---

## Where to see examples

- Chess: `domains/chess/` — walkthrough in `05_chess_example.md`
- Maze: `domains/maze/` — walkthrough in `06_maze_example.md`
- Terrain: `demos/terrain_bucket_demo.py` — walkthrough in `07_terrain_example.md`
- AV / Tic-Tac-Toe: reference profiles under `domains/`.

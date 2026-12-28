> Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
> This program is free software: you can redistribute it and/or modify
> it under the terms of the GNU General Public License as published by
> the Free Software Foundation, either version 3 of the License, or
> (at your option) any later version.
# 17 — Corridor Pipeline Demo

A complete walkthrough of the corridor end-to-end pipeline fixture:

- `demos/corridor_pipeline_demo.py` — headless simulation, world building,
  and scenario presets.
- `demos/visualize_corridor.py` — optional PySide6 + pygame visualiser.
- `demos/visualize_av_deduction.py` — optional AV corridor + deductive reasoning visualiser.
- `tests/test_e2e_pipeline.py` — integration tests for the caller loop.

**Maturity:** this is a **teaching and integration fixture**, not a fifth
reference domain and not production autonomous-driving software. It exists to
show how the five ANYA blocks are wired by a caller over multiple ticks,
using a small spatial-temporal world with explicit units and timestamps.

**One scenario, not a fixed catalogue:** the `intersection` red-light-runner
preset is one worked example. Five presets ship with the fixture, and new
scenarios can be built by adding a `ScenarioSpec` (and, when needed, rules,
constraints, or rendering). The presets are hand-written examples, not an
exhaustive scenario engine or a general traffic simulator.

To run:

```bash
# Headless scenarios (standard library only)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/corridor_pipeline_demo.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/corridor_pipeline_demo.py --scenario intersection

# Optional visualiser (requires pygame and PySide6)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/visualize_corridor.py --scenario intersection

# Optional AV deductive reasoning visualiser (requires pygame and PySide6)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/visualize_av_deduction.py

# Integration tests
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest tests.test_e2e_pipeline -v
```

Assumes you have read `01_introduction.md`, `02_architecture.md`, and the
caller-loop section of `04_building_a_domain.md`.

---

## 1. What the fixture demonstrates

Reference domains such as chess, maze, and AV expose a `make_world()` and are
usually invoked for a single `ThoughtEngine.decide()` call. The corridor
fixture instead runs the complete **steppable caller loop** over many ticks:

```text
ScenarioSpec (ground truth entities, optional time rules)
        │
        ▼
CorridorSimulator.render(tick, timestamp)
        │  raw frame: detections with raw ids, positions, velocities,
        │  agent ids, state, appearance signatures
        ▼
ReaderRegistry ──► CorridorReader.read()
        │  UNKNOWN Objects with space/kinematics/signatures
        ▼
ObjectBook.classify()  (before tracking)
        │  KNOWN vehicle/signal labels, or UNKNOWN
        ▼
Tracker.update()
        │  stable obj_#### ids across changing raw ids
        ▼
WorldState (objects + context + goals + constraints + mode + time)
        │
        ▼
ThoughtEngine.decide()  (Block 4)
        │  Thought Copy → apply candidate → project horizon steps
        │  → predict other agents → evaluate constraints/costs
        │  → select action / fail-safe → DecisionTrace + Episode
        ▼
Caller applies selected action to the real world
        │
        ├─ advance non-ego vehicles by velocity × dt
        ├─ advance world.step and world.timestamp
        ├─ apply scenario rules (signals, blocker movement)
        └─ sync ground-truth simulator from world
        │
        ▼
CorridorStepRecord (before/after snapshots, trace, classification, time)
        │
        └── next tick → CorridorSimulator.render() → ...
```

The fixture exercises:

- perception plugin registration and raw-frame reading;
- Object Book classification before tracking;
- persistent tracked ids across churning per-frame raw ids;
- unknown objects preserved in the trace and recorded in the UnknownBucket;
- `WorldState` construction with metric space, timestamps, goals, modes,
  and constraints;
- Thought Copy projection with predicted other agents;
- hard/soft constraints and deterministic candidate selection;
- controlled-stop fail-safe;
- caller-owned action application, agent advancement, and world time;
- destination-based termination instead of a fixed tick slice.

It is deliberately small and deterministic. There are no neural networks,
learned policies, noise models, or external simulation dependencies.

---

## 2. World building: from `ScenarioSpec` to decision frames

The "world" is built in explicit layers. Nothing is hidden in a scene graph
or physics engine.

### 2.1 Scenario specification and entities

`ScenarioSpec` is the declarative description of a world:

| Field | Meaning |
|---|---|
| `name`, `description` | preset identity and human-readable summary |
| `entities` | ordered mapping of role name → entity dictionary |
| `green_tick` | optional tick when signal state switches to green |
| `lane_ys` | optional lane-centre y coordinates for multi-lane scenarios |
| `intersection_x` | optional x coordinate of a perpendicular intersection |
| `blocker_clear_tick` | optional tick when a stationary blocker pulls aside |
| `destination` | metric goal position, default `(80.0, 0.0)` |
| `max_ticks` | safety cap on loop length |

Entities are created with `_entity(...)`:

```python
def _entity(pos, vel, agent_id=None, state=None, appearance="vehicle"):
    return {
        "pos": [float(pos[0]), float(pos[1])],
        "vel": [float(vel[0]), float(vel[1])],
        "agent_id": agent_id,
        "state": dict(state or {}),
        "appearance": appearance,
    }
```

The **mapping key is the role name** (`ego`, `lead`, `signal`, `debris`,
`cross_vehicle`, `ego_signal`, `cross_signal`, `blocker`, `obstacle`). The
role is later attached to detections and object metadata so the loop, tests,
and visualiser can address entities by role while the engine still uses
ordinary ANYA `Object` records and tracked ids.

Initial world layouts:

| Scenario | Entities (position in metres, velocity in m/s) |
|---|---|
| `baseline` | ego `(0, 0)` at 8; lead `(30, 0)` at 8; signal `(26, 0)` red, green at tick 40; debris `(14, 7)` stationary |
| `intersection` | ego `(0, 0)` at 8; cross_vehicle `(40, -18.8)` moving `(0, 4)`; ego_signal `(32, 5)` green `controls="ego"`; cross_signal `(44, 6)` red `controls="cross"` |
| `blocked_lane` | ego `(0, 0)` at 8; blocker `(20, 0)` stationary; starts clearing at tick 36 |
| `overtaking` | ego `(0, 0)` at 8; lead `(14, 0)` at 4; lanes at `y=0.0` and `y=2.5` |
| `unavoidable` | ego `(0, 0)` at 8; obstacle `(1.5, 0)` stationary inside the collision margin |

Vehicle appearance/state uses `"status"` (`moving` / `stopped`) and
`"speed_limit"`. Signals use `"state"` (`red` / `green`, and the evaluator
also recognises `yellow`) plus optional `"controls"` (`"ego"` or `"cross"`).
The `appearance` key selects a 3-number shape signature from `APPEARANCE`:
vehicles use `[0.92, 0.79, 0.09]`, signals `[0.11, 0.21, 0.88]`, and debris
`[0.45, 0.45, 0.45]`.

### 2.2 Ground-truth simulator and raw frames

`CorridorSimulator` owns the ground-truth copy of the scenario entities. It
is a simple kinematic frame generator, not a physics engine.

`render(tick, timestamp)` returns:

```json
{
  "frame_id": "frame_0000",
  "timestamp": 0.0,
  "detections": [
    {
      "raw_id": "raw_000_0",
      "role": "ego",
      "position": [0.0, 0.0],
      "velocity": [8.0, 0.0],
      "agent_id": "agent_ego",
      "state": {"status": "moving", "speed_limit": 12.0},
      "features": {"shape": [0.92, 0.79, 0.09]}
    }
  ]
}
```

Important details:

- Raw ids are regenerated every tick (`raw_000_0`, `raw_001_0`, ...),
  intentionally forcing the tracker to maintain identity.
- Positions and velocities are plain 2D metric tuples.
- No sensor noise, occlusion, or detection dropout is simulated; the fixture
  isolates the pipeline and world-building contract.
- The visual "shape" signature is just a 3-number appearance vector; the
  Object Book matches on it, not on a rendered image.

### 2.3 Reader: raw detections become UNKNOWN objects

`CorridorReader` is a `PerceptionPlugin` registered in a `ReaderRegistry`.
Its `read()` method converts each detection into a core `Object`:

```python
Object(
    id="raw_000_0",                 # replaced by tracker with obj_####
    class_name="UNKNOWN",
    class_type="object",
    domain_state=dict(det["state"]),
    agent_id=det.get("agent_id"),
    signature={"shape": [0.92, 0.79, 0.09]},
    signature_valid={"shape": True},
    space={"position": (0.0, 0.0)},
    kinematics={"velocity": (8.0, 0.0)},
    state="UNKNOWN",
    recognition_confidence=0.0,
    metadata={"role": "ego"},
)
```

The reader deliberately does **not** assign class names. That keeps
recognition in the Object Book (Block 2), where it belongs.

### 2.4 Object Book: classify before tracking

`make_book()` creates two human-taught concepts:

| Concept | `class_type` | Allowed actions | Shape template | Thresholds |
|---|---|---|---|---|
| `vehicle` | `object` | `move`, `stop`, `change_lane` | `[0.9, 0.8, 0.1]` | distance ≤ 0.3, confidence ≥ 0.5 |
| `signal` | `context_fact` | none | `[0.1, 0.2, 0.9]` | distance ≤ 0.3, confidence ≥ 0.5 |

`classify_objects(book, objects, memory, frame_id)` runs
`ObjectBook.classify()` over the perception objects **before**
`Tracker.update()`:

- A `MATCH` sets `class_name`, `class_type`, `state="KNOWN"`,
  `recognition_confidence`, and `actions_allowed`.
- An `UNKNOWN` or `DISPUTED` result sets `class_name="UNKNOWN"` and clears
  `actions_allowed`.
- Classification before tracking means the tracker stores labelled copies and
  can preserve labels during re-acquisition. Classifying afterwards would
  leave tracked copies unlabeled.

The debris in `baseline` stays `UNKNOWN`, ends up in
`trace["unknown_objects"]`, and is recorded in the UnknownBucket using its
stable tracked id (not its changing raw id).

### 2.5 Tracker: stable identity across ticks

The fixture creates:

```python
Tracker(max_missed_frames=2, position_gate=3.5)
```

`Tracker.update(perception.objects, perception.timestamp)` greedily assigns
detections to tracks and returns objects with stable ids such as
`obj_0001`, `obj_0002`, etc. Track records also carry `first_seen`,
`last_seen`, last position/velocity, and missed-frame counts.

The rule `position_gate=3.5` metres is chosen to tolerate motion between
ticks (max ego step is 0.8m at 8 m/s and 0.1s) while remaining a meaningful
distance gate. Role metadata is preserved on tracked objects, so the caller
can recover `tracked_by_role` each tick.

### 2.6 WorldState and context

On the first tick, `CorridorScenario.step()` constructs:

```python
WorldState(
    world_id="corridor_world_0",
    parent_world_id=None,
    step=0,
    time_step=0.1,
    timestamp=0.0,
    domain="corridor",
    time_model="continuous",
    mode="normal",
    objects={obj.id: obj for obj in tracked},
    agents={},
    context={
        "ego_id": ego_obj.id,
        "agent_id": "agent_ego",
        "destination": [80.0, 0.0],
        "initial_goal_distance": 80.0,
        "cruise_speed": 8.0,
        # optional:
        # "lane_ys": [0.0, 2.5]
        # "intersection_x": 40.0
    },
    goals=[make_goal()],
    constraints=list(CONSTRAINTS),
    attachments={},
)
```

On later ticks, `world.objects` is replaced with the current tracked objects
and `world.step` / `world.timestamp` are updated to the current frame before
calling the engine. The world therefore always represents the current
perceived state; projection happens on deep copies owned by the engine.

### 2.7 `CorridorProfile`: domain semantics

`PROFILE = CorridorProfile()` is the domain hook boundary. It declares:

- `name="corridor"`, `state_space="metric"`, `time_kind="continuous"`;
- state fields `status`, `speed_limit`, `state`;
- one shape signature channel of length 3;
- action schemas `move`, `stop`, `change_lane`;
- modes `normal` and `cautious`, each with the same action schemas and
  constraints, transition `normal ↔ cautious`, fail-safe `controlled_stop`;
- hard constraints `collision_avoidance`, `red_light_stop`;
- soft constraints `navigation`, `comfort`;
- constraint precedence `safety → contextual → navigation → comfort`;
- unknown policy `cautious` with inflation radius 1.0 and fail-safe on a
  critical unknown; abandonment threshold 0.8.

The hooks implemented by the profile are the same hooks the core expects:
`generate_candidates`, `apply_candidate`, `active_agent_ids`,
`predict_agent_action`, `evaluate_candidate`, `invoke_fail_safe`,
`fallback_modes`, and `is_terminal`.

---

## 3. One tick, step by step

`CorridorScenario.step()` is the whole caller loop in one place:

1. **Frame timestamp and raw frame** — `tick = self.tick_index`,
   `frame_ts = round(tick * 0.1, 6)`, then
   `CorridorSimulator.render(tick, frame_ts)`.
2. **Perception** — `ReaderRegistry.read("corridor", raw_frame, ...)` invokes
   `CorridorReader`, producing UNKNOWN objects.
3. **Classification** — `classify_objects(...)` runs the Object Book and
   keeps the raw-id → match-result map for reporting.
4. **Tracking** — `Tracker.update(..., perception.timestamp)` produces
   persistent `obj_####` objects. The loop verifies every role required by
   the `ScenarioSpec` is present.
5. **Reporting state** — builds `classification` entries, appends tracked
   ids to `tracked_ids_by_role`, and records UNKNOWN objects in the
   UnknownBucket by stable tracked id.
6. **World snapshot** — creates the first `WorldState` or updates the
   existing one; captures `objects_before`, `world_step_before`,
   `world_time_before`, `ego_before`, `roles_before`, and
   `light_before` for the step record.
7. **Decision** — `engine.decide(world, PROFILE, trace_id=...)`:
   - admits objects to working memory (salience, capacity 7, ego pinned);
   - generates candidates via `generate_candidates`;
   - copies the world with `copy_world` for each candidate;
   - applies the candidate action, advances projected time, predicts other
     active agents through `predict_agent_action`, and evaluates constraints
     and costs through `evaluate_candidate`;
   - ranks candidates by `(feasible, total_violation, cost, action_id)`;
   - falls back through modes or invokes `controlled_stop` fail-safe;
   - emits a `DecisionTrace` and stores an `Episode`.
   Defaults for the fixture: `horizon=2`, `max_projections=200`,
   `budget_ms=50.0`.
   `predict_agent_action` returns a constant-velocity `move` with confidence
   0.9 for moving non-ego vehicles and a stationary `stop` with confidence
   0.95 for stopped vehicles.
8. **Apply selected action** — `PROFILE.apply_candidate(world, action)` moves
   the ego on the real `WorldState` (never on a Thought Copy).
9. **Advance other agents** — `simulator.advance_other_agents(world)` moves
   every non-ego vehicle by `velocity × world.time_step`.
10. **Advance world time** — `world.step += 1` and
    `world.timestamp = frame_ts + 0.1`.
11. **Scenario rules** — `simulator.apply_scenario_rules(world,
    world.step)` applies time-varying facts: the baseline signal turns green
    at `green_tick`, and a blocker begins pulling to the shoulder at
    `blocker_clear_tick`.
12. **Sync ground truth** — `simulator.sync_from_world(world)` writes the
    post-action positions, velocities, and states back into the simulator
    truth so the next raw frame reflects the new state.
13. **After snapshot** — captures `ego_after`, `roles_after`, `light_after`,
    `ego_speed_after`, `world_step_after`, `world_time_after`.
14. **Termination check** — `finished_reason` becomes `"fail_safe"`,
    `"destination"`, or `"max_ticks"` according to the trace and
    `_ego_reached_destination` (`x ≥ 80 - 1e-6` and `|y - 0| ≤ 0.5`).
15. **Record** — appends a `CorridorStepRecord` containing raw ids,
    classification, tracked ids, before/after roles, selected action and
    schema, full `DecisionTrace`, world step/time before and after, and
    destination flag; increments `tick_index`.

`CorridorScenario.run()` resets the scenario and repeats `step()` until
`finished` is true.

---

## 4. Spatial and temporal semantics

### Space

- Coordinates are 2D metres. `x` runs along the main corridor from `0m` to
  the destination at `80m`; `y=0` is the ego lane centre.
- Euclidean distance is used for collision checks, signal stop-zone checks,
  and goal distance.
- `COLLISION_MARGIN = 2.0m` is a point-to-point safety radius in the
  evaluator.
- `SPEED_LIMIT = 12.0 m/s`, `CRUISE_SPEED = 8.0 m/s`, and destination
  distance feed soft costs.
- `overtaking` adds lane centres `y=0.0` and `y=2.5`; changing lane moves to
  the other lane centre and changes back to reach the destination lane.
- `intersection` adds a perpendicular cross street at `x=40m`. The
  defensive-yield rule treats a crossing vehicle as conflicting when it is
  within `±3m` of `x=40m`, within `±6m` of `y=0`, and moving predominantly
  in y (`|vy| > |vx|`).
- The visualiser maps the same metric coordinates to pixels (Section 7).

### Time

- `TIME_STEP = 0.1s` (10 Hz ticks). `frame_timestamp = tick * 0.1`;
  `world.step` and `world.timestamp` advance in lockstep.
- Positions evolve by `v * dt` for other agents and for ego `move` /
  `change_lane` candidates.
- Thought Copy projection uses a default horizon of `2` steps (`0.2s`):
  step 1 applies the ego candidate; step 2 predicts other active agents using
  their domain policy.
- Baseline signal changes from red to green when `world.step >= 40`
  (4.0s). The intersection preset's signals are static (ego green, cross red)
  for its whole run.
- The intersection cross vehicle starts at `y=-18.8m` and moves at `4 m/s`,
  reaching `y=0` around tick 47 (4.7s). The ego yields at tick 42 and remains
  stopped for 19 ticks while the cross vehicle occupies the conflict zone,
  then resumes at tick 61. The run finishes at tick 119
  (`world.step=119`, `world.timestamp=11.9s`) with a minimum ego/cross
  separation of `6.4m`.
- `blocked_lane` has a stationary blocker at `x=20m`; from tick 36 the
  scenario rule gives it `2.5 m/s` in +y until it reaches the shoulder at
  `y=6m`, then it stops.
- `unavoidable` places a stopped obstacle `1.5m` ahead (inside the 2m
  collision margin), so every candidate is rejected on tick 0 and the
  controlled-stop fail-safe is invoked immediately.

These are real spatial and temporal decision inputs, not a pre-rendered
animation. At the same time, this is a simplified 2D kinematic model: there
is no acceleration/steering dynamics, no continuous-time integration, no
oriented bounding-box collision or swept volume, and no sensor noise.
`change_lane` snaps to the target `y` in one tick. The `CorridorProfile`
declares `state_space="metric"` and `time_kind="continuous"`, while the
fixture executes fixed discrete `0.1s` steps.

---

## 5. Constraints, costs, modes, and signal precedence

### Hard constraints

- **Collision avoidance** — after projection, for every non-ego, non-signal
  object, if `distance(ego, obj) < COLLISION_MARGIN` (2.0m), the candidate is
  infeasible with a `safety: collision ...` rejection. This is a point
  distance check, not a vehicle footprint test.
- **Red-light stop** — declared as `red_light_stop`. In
  `evaluate_candidate`, only signals with `controls` in `("ego", "all")`
  (default `"ego"`) apply to the ego. If the projected ego is within
  `LIGHT_STOP_ZONE = 5.0m` of the signal position and the candidate is
  `move`/`change_lane` with positive speed:
  - `red` → hard violation
    `safety: red signal ... at distance ...m (must stop)`;
  - `yellow` → soft comfort reason.
  `stop` stays feasible. Signals with `controls="cross"` are skipped here.
- **Intersection defensive yield** — when a moving candidate is projected at
  an intersection (`context["intersection_x"]`), a crossing vehicle is
  treated as a conflict if it is a `vehicle` within `±3m` of
  `intersection_x`, within `±6m` of `y=0`, and moving predominantly in y
  (`|vy| > |vx|`). If the projected ego is past
  `stop_line = intersection_x - 6.0m` (`34.0m` for the preset), the candidate
  is infeasible with a collision-risk rejection referencing the cross
  vehicle and its ignored red signal. This rule adds a defensive gap even
  though the cross signal is red.

### Soft costs and mode fallback

- `navigation`: `0.99 × (remaining distance / initial distance)`;
- `comfort`: `0.01 × (speed / speed_limit)²`;
- `lane_discipline`: up to `0.003` extra when off the destination lane;
- total cost is capped at `1.0`; engine sorting uses
  `(feasible, total_violation, cost, action_id)`.

Modes are `normal` and `cautious` with mutual fallback; the fail-safe hook
`controlled_stop` zeroes ego velocity, marks it stopped, and returns a
structured `fail_safe` record. In `unavoidable`, this is invoked on tick 0.

### Signal precedence clause

- A signal with `controls="ego"` or `"all"` governs ANYA. While it is red,
  moving forward is a hard safety violation: ANYA must stop and must not
  proceed, even if crossing traffic is running its own red light.
- A signal with `controls="cross"` is context for other traffic only and
  must never apply or relax the ego red-light constraint. A red-light runner
  adds a defensive yield rule; it does not give ANYA permission to proceed on
  its own red signal.
- **Current preset coverage / implementation note:** `intersection`
  exercises ego green + cross traffic red (a red-light runner). If a scenario
  adds ego red while cross traffic also runs red, the red-light check must be
  anchored to ANYA's approach / stop line, not the roadside signal pole
  position: the current check uses Euclidean distance to the signal object,
  and the intersection `ego_signal` is roadside at `(32m, 5m)` while ego
  drives at `y=0` (minimum distance `5.0m`, not strictly `< 5.0m`). That
  combined ego-red + runner case is not one of the shipped presets and is not
  covered by the current red-zone geometry.

---

## 6. Scenario catalogue and observed timelines

All reachable presets run until the ego reaches `(80, 0)`; `unavoidable`
stops on fail-safe.

| Preset | Entities / world | Observed behavior | End |
|---|---|---|---|
| `baseline` | ego, lead, signal red→green at tick 40, stationary unknown debris | Ego stops for red at tick 26, resumes when the signal turns green, follows lead, finishes at `(80, 0)`. Debris remains UNKNOWN with one stable tracked id in the bucket. | 114 ticks, `destination`, `world.step=114`, `world.timestamp=11.4s` |
| `intersection` | ego, cross_vehicle `(40, -18.8)` at `4 m/s` in +y, ego green signal, cross red signal (`controls="cross"`) | Ego yields at tick 42 at `x=33.6m` before the stop line (`x=34m`) because the cross vehicle enters the conflict zone; stops for 19 ticks; resumes at tick 61; minimum separation `6.4m`; finishes at `(80, 0)`. | 119 ticks, `destination`, `world.step=119`, `world.timestamp=11.9s` |
| `blocked_lane` | ego, stationary blocker at `(20, 0)` | Ego stops at tick 22 for the collision margin; blocker starts clearing to the shoulder (`y=6m`) at tick 36 at `2.5 m/s`; ego resumes and finishes at `(80, 0)`. | 120 ticks, `destination`, `world.step=120`, `world.timestamp=12.0s` |
| `overtaking` | ego, slower lead at `LEAD_SLOW_SPEED=4 m/s`, two lanes `y=0` and `y=2.5` | `move` is rejected by the collision constraint; ego selects `change_lane` to pass, then changes back to `y=0`; no stops; finishes at `(80, 0)` ahead of lead. | 100 ticks, `destination`, `world.step=100`, `world.timestamp=10.0s` |
| `unavoidable` | ego, stationary obstacle at `(1.5, 0)` inside the 2m margin | All candidates are infeasible on tick 0; `controlled_stop` fail-safe is invoked; ego stays at `(0, 0)`. | 1 tick, `fail_safe`, `world.step=1`, `world.timestamp=0.1s` |

The same `CorridorScenario` class drives the headless CLI, the visualiser,
and the integration tests. Scenario selection is by `--scenario <name>` or
the visualiser dropdown.

---

## 7. Visualiser

`demos/visualize_corridor.py` is an optional PySide6 + pygame desktop view.
The headless demo and tests remain standard-library only.

- **Canvas:** 1160 × 608 px. The scene is 470 px high; the HUD is the bottom
  118 px plus a 20 px separator area.
- **Main road mapping:** `ROAD_LEFT=54`, `ROAD_RIGHT=1106`,
  `X_SCALE=(1106-54)/80 = 13.15 px/m`; default `LANE_Y=326`,
  `Y_SCALE=X_SCALE`. Single-lane road half-width is 3.0m; two-lane road half
  width is 4.5m.
- **Intersection viewport:** `INTERSECTION_Y_MIN=-20.0m`,
  `INTERSECTION_Y_MAX=16.0m` are mapped onto the cross-street vertical extent
  `48..450 px` (span 402 px, scale ≈ 11.17 px/m), with
  `view_lane_y ≈ 226.7 px`. That makes the cross vehicle at `y=-18.8m`
  visible from tick 0 instead of entering from below the old viewport.
- **Drawing:** cross street and dashed centreline, crosswalk stripes,
  intersection labels, road edges, lanes, destination marker, signal poles
  with active red/yellow/green lamps and glow, signal stop zones, ego path
  trail, candidate next-step overlay, collision-risk marker, and vehicles
  rotated to face `atan2(vy, vx)` with a velocity arrow.
- **HUD:** scenario title, tick/timestamp, both signal states, ego position
  and speed, mode, selected action/cost, decision latency, episode count,
  unknowns, fail-safe status, Object Book classification list, and evaluated
  candidates.
- **Controls:** scenario dropdown, Step Once, Play/Pause, Reset, overlay
  checkbox, step-delay slider. Launch with `--scenario <name>` (argument
  parsing uses `parse_known_args` so Qt arguments pass through).

The visualiser is a view over `CorridorScenario` records; it does not modify
core or domain files.

---

## 8. How to build another scenario

The five presets are examples, not a fixed list. A new scenario follows the
same world-building pattern:

1. **Register a name and description** in `SCENARIO_NAMES` and
   `SCENARIO_DESCRIPTIONS`.
2. **Add a branch in `make_scenario_spec(name)`** that returns a
   `ScenarioSpec` with entities via `_entity(...)`. Use a vehicle appearance
   for moving agents (with an `agent_id` for ego/non-ego predictions), a
   signal appearance for signals, and optional `state` dictionaries.
3. **Set scenario-level fields** (`lane_ys`, `intersection_x`, `green_tick`,
   `blocker_clear_tick`, `destination`, `max_ticks`) when the world needs
   them.
4. **Add world rules if needed** in `CorridorSimulator.apply_scenario_rules`
   for time-varying facts (signals, moving blockers, etc.), and in
   `advance_other_agents` / `sync_from_world` only if the new entity behaves
   differently from existing vehicles.
5. **Extend the profile hook behavior** if the new scenario needs new
   candidate types (`generate_candidates` / `apply_candidate`), new
   predictions (`predict_agent_action` / `active_agent_ids`), or new spatial
   constraints (`evaluate_candidate`). For example, a new action needs an
   `ActionSchema` on `CorridorProfile` and deterministic `apply_candidate`
   semantics.
6. **Extend the visualiser** if the new scenario introduces new geometry or
   roles (new road layout, viewport mapping, labels, colors).
7. **Add an integration test** in `tests/test_e2e_pipeline.py` that asserts
   tracking stability, expected decisions, spatial gaps, timing, and
   termination, plus the generic preset sweep.

Skeleton:

```python
if name == "my_scenario":
    return ScenarioSpec(
        name=name,
        description=SCENARIO_DESCRIPTIONS[name],
        entities={
            "ego": _entity(
                (0.0, 0.0), (CRUISE_SPEED, 0.0), "agent_ego", vehicle_state
            ),
            "other": _entity(
                (25.0, 0.0), (0.0, 0.0), "agent_other", stopped_state
            ),
        },
        destination=(80.0, 0.0),
        max_ticks=250,
    )
```

Caveat: this is a small fixture with a single corridor profile. Materially
different geography (curved roads, multi-way junctions, traffic phases,
oriented vehicle footprints, dynamic lanes) would require extending the
profile/world semantics or building a separate domain profile — not just
adding an entity.

---

## 9. Tests and verification

`tests/test_e2e_pipeline.py` contains `CorridorPipelineTests` with 14 tests:

- `test_frames_and_timestamps_advance`
- `test_tracker_keeps_stable_ids_across_churning_raw_ids`
- `test_object_book_classification_and_unknown_bucket`
- `test_all_agents_and_world_advance`
- `test_red_light_stops_and_green_light_resumes`
- `test_lead_prediction_in_projection`
- `test_trace_and_episode_every_tick`
- `test_budget_reaches_engine_and_exhausts`
- `test_fail_safe_on_impossible_scene`
- `test_all_scenario_presets_run_to_destination_or_fail_safe`
- `test_intersection_cross_traffic_yields_then_resumes`
- `test_blocked_lane_stops_for_stationary_obstacle_then_resumes`
- `test_overtaking_changes_lane_passes_and_returns`
- `test_unavoidable_scene_invokes_fail_safe`

They verify frame/timestamp progression, role tracking, classification and
UnknownBucket behavior, agent/world advancement, red/green signal behavior,
projection prediction, trace/episode emission, budget propagation and
exhaustion, fail-safe selection, per-preset termination, and scenario-specific
spatial/temporal outcomes.

Run the integration tests or the full suite:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest tests.test_e2e_pipeline -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest discover -s tests -t .
```

The full suite reports 237 tests on `deduction_world_interaction` (`219` on `inductive_generalisation`, `197` on `master`). Optional visualiser smoke test (offscreen):

```bash
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  python3 -c "
from PySide6.QtWidgets import QApplication
from demos.visualize_corridor import CorridorVisualizer
from demos.corridor_pipeline_demo import SCENARIO_NAMES
app = QApplication([])
win = CorridorVisualizer(scenario='intersection')
for name in SCENARIO_NAMES:
    win.combo_scenario.setCurrentIndex(win.combo_scenario.findData(name))
    while not win.scenario.finished:
        win._tick()
    assert not win.canvas.pixmap().isNull()
print('visualiser smoke OK')
app.quit()
"
```

---

## 10. Key constants

| Constant | Value | Role |
|---|---|---|
| `TIME_STEP` | `0.1s` | world tick duration |
| `CRUISE_SPEED` | `8.0 m/s` | default ego speed |
| `LEAD_SLOW_SPEED` | `4.0 m/s` | slower lead in overtaking |
| `CROSS_SPEED` | `4.0 m/s` | cross traffic speed |
| `INTERSECTION_X` | `40.0m` | intersection centre |
| `INTERSECTION_YIELD_DISTANCE` | `6.0m` | stop-line clearance before intersection |
| `INTERSECTION_CONFLICT_ZONE` | `6.0m` | half-width of cross-traffic y conflict zone |
| `INTERSECTION_CROSS_TOLERANCE` | `3.0m` | cross-traffic x window around intersection |
| `COLLISION_MARGIN` | `2.0m` | hard point-distance margin |
| `LIGHT_STOP_ZONE` | `5.0m` | signal stop-zone radius in evaluator |
| `SPEED_LIMIT` | `12.0 m/s` | comfort speed reference |
| `DESTINATION_X` | `80.0m` | goal position along corridor |
| `GREEN_TICK` | `40` | baseline red→green change tick |
| `PASSING_LANE_Y` | `2.5m` | overtaking lane center |
| `BLOCKER_CLEAR_TICK` | `36` | blocked-lane clearing start |
| `BLOCKER_CLEAR_SPEED` | `2.5 m/s` | blocker shoulder-clearing speed |
| `BLOCKER_SHOULDER_Y` | `6.0m` | blocker pull-off y position |
| `TRACK_POSITION_GATE` | `3.5m` | tracker association gate |
| default `horizon` | `2` steps | Thought Copy projection horizon |
| default `max_projections` | `200` | engine candidate projection cap |
| default `budget_ms` | `50.0ms` | think-time budget |

Per-scenario `max_ticks`: baseline 250, intersection 250, blocked_lane 300,
overtaking 220, unavoidable 10; `DEFAULT_MAX_TICKS = 400`.

---

## 11. Limits, non-goals, and gotchas

- **Not a fifth domain.** The fixture lives in `demos/`; it uses core blocks
  and `DomainProfile` hooks but intentionally does not add a new package
  under `domains/`.
- **Simplified physics and sensing.** No noise, occlusion, dropout,
  acceleration limits, steering model, oriented footprints, or swept-volume
  checks. `stop` and `move` change velocity immediately; `change_lane` snaps
  to the target lane y in one tick.
- **Short projection horizon.** Default `horizon=2` means 0.2s of projected
  time; intersection safety also depends on the coded defensive-yield rule.
- **Coded traffic semantics.** Signals and blockers are driven by scenario
  rules, not a general traffic controller; the intersection preset's signals
  are static.
- **Rule-based fixture, not inductive teaching.** The corridor scenarios use
  coded domain constraints and policies, not `core/generalize.py`. For
  inductive concept layers and shared-intersection composition, run
  `demos/concept_interaction.py` (see `docs/03_core_reference.md`) or the
  AV deduction visualiser `demos/visualize_av_deduction.py` (see
  `docs/18_av_deduction_demo.md`).
- **Red-light runner caveat.** The shipped intersection preset is ego green +
  cross red; it does not exercise ego red + runner. The existing red-light
  check is distance-to-signal based and does not cover the roadside
  `(32, 5)` ego signal for an ego on `y=0`; add stop-line-anchored geometry
  and a regression test before building that combined scenario.
- **Classification before tracking.** Keep it in that order so tracks and
  re-acquisition carry labels; also feed UnknownBucket with tracked ids, not
  per-frame raw ids.
- **World advancement is caller-owned.** `ThoughtEngine.decide()` projects on
  copies and never moves other agents or advances time. The fixture's
  `CorridorScenario.step()` is the explicit place where real time advances
  and ground truth is synced.

> Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
> This program is free software: you can redistribute it and/or modify
> it under the terms of the GNU General Public License as published by
> the Free Software Foundation, either version 3 of the License, or
> (at your option) any later version.
# 18 — AV Corridor Deductive Reasoning Visualiser

A complete walkthrough of the AV corridor deductive reasoning visualiser:

- `demos/visualize_av_deduction.py` — the visualiser itself
- `core/generalize.py` — `evaluate_concept_chain()` for runtime concept matching
- `core/teacher.py` — `teach_instance()` for one-shot concept teaching

**Maturity:** this is a **teaching visualiser**, not a reference domain. It
exists to show how the Thought Engine's decision process and the inductive
generalisation system's concept chain evaluation can be displayed side by
side in a single live desktop window. The AV intersection scene is a minimal
corridor-like setup — not autonomous-driving software.

> **Note (bidirectional Thought-Copy deductions):** The visualiser enables
> `EngineConfig(enable_thought_deductions=True)` and shares its `ObjectBook`
> with `ThoughtEngine`. On every projection step, `AVProfile.derive_relations()`
> computes `approaches`, `blocks`, and `hits` from actual positions and
> velocities inside the Thought Copy, and `evaluate_concept_chain()` records
> matching concepts in `WorldState.deductions` and `DecisionTrace["deductions"]`.
> Only `active` and `provisional` concepts are evaluated (`disputed`/`retired`
> are skipped), including rule-backed concepts and compositions. `STOPS_AT`
> starts as `provisional` (read-only observation); toggling **Promote STOPS_AT
> (active effect)** calls `ObjectBook.promote()` to make it `active` so
> `AVProfile.apply_deduction_effect()` halts the ego and records
> `must_yield_to` inside the Thought Copy. Unchecking calls `ObjectBook.demote()`
> to return it to `provisional`; both record a version-history entry.
> Binding enumeration is capped by `max_deduction_bindings` (default `256`;
> `0` = unlimited) with truncation traced. Deduction records round-trip through
> `save_world()`/`load_world()` but are excluded from `state_hash()`.
> The visualiser composes `STOPS_AT` manually and does not enable automatic
> composition. The separate opt-in `EngineConfig.enable_auto_composition`
> feature proposes `provisional` `AND` concepts from co-occurring shared-object
> matches on the decision trace without mutating the shared `ObjectBook`. Both
> flags default to `False`.

To run:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/visualize_av_deduction.py
```

Requires `pygame` and `PySide6`. The core engine and domain profiles remain
standard-library only; the headless deduction demo needs `pygame` to
rasterise PNG frames but opens no window and does not need `PySide6`.

Assumes you have read `01_introduction.md`, `02_architecture.md`,
`03_core_reference.md` (especially the `evaluate_concept_chain` and
`teach_instance` sections), and `17_corridor_demo.md`.

---

## 1. What the visualiser shows

The visualiser merges two views of ANYA's reasoning into one window:

**AV corridor intersection scene** (pygame canvas, left):

- A horizontal road with lane markings, distance markers, and an intersection
  crossing vertically.
- An ego vehicle (blue) that drives from left to right, a lead vehicle (grey)
  ahead, a pedestrian near the intersection, and a traffic signal.
- Collision-risk glow around the ego, path trail behind it, velocity arrows,
  and stop-zone overlays.
- The concept chain evaluation result is overlaid directly on the scene
  (green/red banner for match/no-match).

**Decision & deduction panels** (PySide6 widgets, right):

- Three tabbed panels: **Decision** (Thought Engine trace), **Concept Chain**
  (per-concept match status, why-no-match details, and a summary of Thought
  Engine deduction records), **Candidates** (all evaluated actions with
  costs and violations).
- Play/Pause/Step/Reset controls, **Show concept chain**, **Promote STOPS_AT
  (active effect)** (promote/demote), and speed slider.

---

## 2. Architecture — four classes

The visualiser is built from four classes, each with a single responsibility:

| Class | File location | Role |
|---|---|---|
| `DeductionPipeline` | `demos/visualize_av_deduction.py` | Teaches APPROACHES and BLOCKS via `teach_instance()`, composes STOPS_AT from them, promotes/demotes STOPS_AT via `ObjectBook.promote()`/`demote()`, and evaluates the chain against live scene objects |
| `AVSceneState` | `demos/visualize_av_deduction.py` | Builds a custom AV world with the ego far behind the intersection, runs the Thought Engine loop, and advances all objects visually |
| `SceneRenderer` | `demos/visualize_av_deduction.py` | Draws the full scene on a pygame surface — road, vehicles, signals, HUD bar, concept overlay |
| `AVDeductionVisualizer` | `demos/visualize_av_deduction.py` | PySide6 `QMainWindow` that composes the canvas QLabel, control panel, and tabbed info panels |

---

## 3. The concept chain

The deductive chain evaluated on every tick is:

```text
STOPS_AT(obj_1, obj_2, obj_3) :=
    APPROACHES(obj_1, obj_2)  ∧  BLOCKS(obj_3, obj_2)
```

Where:

- **`obj_1`** — the ego vehicle (must have a `can_move` affordance and an
  `approaches` relation toward the intersection)
- **`obj_2`** — the intersection (must have a `can_block` affordance)
- **`obj_3`** — a pedestrian or other vehicle (must have a `blocks` relation
  toward the intersection)

### How the concepts are created

In `DeductionPipeline.__init__()`:

1. **APPROACHES** is taught via `teach_instance()` with a car heading toward
   an intersection over three steps. The deduced layer (`APPROACHES::L1`)
   generates a recognizer spec that checks: is `obj_1` a rigid body with
   `can_move`/`can_collide` affordances, and does it have a `relation(obj_1,
   approaches, obj_2)`?

2. **BLOCKS** is taught via `teach_instance()` with a pedestrian standing at
   the intersection with a `blocks` relation. The deduced layer
   (`BLOCKS::L1`) checks: is `obj_1` a rigid body with a `relation(obj_1,
   blocks, obj_2)`?

3. **STOPS_AT** is composed manually as a `Concept` with
   `composition={"operator": "AND", "bases": ["APPROACHES", "BLOCKS"]}` and a
   `role_map` that binds the shared object (`obj_2` = intersection) across
   both base concepts.

### How attributes flow into predicates

Every concept's `recognizer_spec` contains a `when` list — predicates compiled
from the object attributes of the taught instance. Each predicate checks one
specific property of a bound object. This is the chain:

**APPROACHES::L1** checks these predicates against the bound objects:

```
obj_1 (car)                          obj_2 (intersection)
┌──────────────────────────────┐     ┌─────────────────────┐
│ supertype = "rigid_body"     │────→│ has_property(supertype, rigid_body)     │
│ material.rigid = True        │────→│ has_property(material.rigid, True)      │
│ material.deformable = False  │────→│ has_property(material.deformable, False)│
│ affordances = [can_move]     │────→│ has_property(affordances, can_move)     │
│ affordances = [can_collide]  │────→│ has_property(affordances, can_collide)  │
│ relations.approaches→obj_2   │────→│ relation(approaches, obj_2)             │
└──────────────────────────────┘     └─────────────────────────────────────────┘
                                     supertype = "rigid_body"     │
                                     affordances = [can_block]    │
                                     └────────────────────────────┘
```

**BLOCKS::L1** checks:

```
obj_1 (pedestrian)                     obj_2 (intersection)
┌──────────────────────────────┐     ┌─────────────────────┐
│ supertype = "rigid_body"     │────→│ has_property(supertype, rigid_body)    │
│ material.rigid = True        │────→│ has_property(material.rigid, True)     │
│ material.deformable = False  │────→│ has_property(material.deformable, False)│
│ affordances = [can_block]    │────→│ has_property(affordances, can_block)   │
│ affordances = [can_move]     │────→│ has_property(affordances, can_move)    │
│ relations.blocks→obj_2       │────→│ relation(blocks, obj_2)                │
└──────────────────────────────┘     └────────────────────────────────────────┘
                                     supertype = "rigid_body"    │
                                     affordances = [can_block]   │
                                     └───────────────────────────┘
```

**STOPS_AT** then composes these via AND:

```
APPROACHES::L1 ✓  ──┐
                     ├── AND ──→  STOPS_AT ✓
BLOCKS::L1 ✓    ──┘
```

The **Attribute Flow** tab (PySide6 visualiser) or the **Attribute Flow**
section (headless/pygame visualisers) shows this mapping live: each line
lists the object, its attribute value, the predicate that checks it, and
a ✓ or ✗ indicating whether that specific predicate passed.

### Concept status, promotion, and effects

The human layers (`APPROACHES` and `BLOCKS`) are created as `active`, while
their deduced layers (`APPROACHES::L1`, `BLOCKS::L1`) start as `provisional`.
`STOPS_AT` is also added as `provisional`. The engine evaluates both `active`
and `provisional` concepts, but **only `active` concepts may invoke
`profile.apply_deduction_effect()`**; provisional matches are read-only
observations recorded in `WorldState.deductions`.

The **Promote STOPS_AT (active effect)** checkbox flips the composed concept
through `ObjectBook.promote()` and `ObjectBook.demote()` (with version-history
entries) rather than assigning `Concept.status` directly. When active,
`AVProfile.apply_deduction_effect()` halts the ego in the Thought Copy and
records `must_yield_to`; when demoted back to `provisional`, the deduction is
still observed on the trace but has no effect on projected state.

### Live evaluation

Every tick, `build_deduction_bound()` maps the live world objects into the
three roles and `evaluate_concept_chain()` walks the chain:

```python
matched, trace = deduction.evaluate(bound_objects)
```

The trace returns concept names like
`["STOPS_AT", "BLOCKS::L1", "BLOCKS", "APPROACHES::L1", "APPROACHES"]`
and the visualiser re-evaluates each concept's recognizer_spec against the
live bound objects (with role-map remapping) to show each as matched (✓)
or not matched (✗) — independently of the chain's overall verdict.

Composition bases that are missing, cyclic, or unruled evaluate as `False`
for an explicit composition (`AND` requires every base; `OR` succeeds when
any base matches), while an unruled parent lineage remains neutral. The
Thought Engine's per-projection deduction summary is exposed in
`DecisionTrace["deductions"]` alongside `max_bindings`, `bindings_truncated`,
`deductions_count`, `effects_applied`, `records`, and `auto_composed`.

---

## 4. The intersection scene

The scene is built from scratch in `_make_av_world()`:

**World layout:**

| Element | Position | Notes |
|---|---|---|
| Ego vehicle | `(-30.0, 0.0)m` | Cruises at 8.0 m/s toward the intersection |
| Lead vehicle | `(-5.0, 0.0)m` | Moves at 4.0 m/s ahead of the ego |
| Pedestrian | `(10.0, 3.5)m` | Standing above the intersection — the "blocker" |
| Traffic light | `(8.0, 0.0)m` | Green signal showing |
| Intersection centre | `(10.0, 0.0)m` | The shared object for concept binding |

The ego starts 30 metres left of the intersection so there is room to watch
it approach. The pedestrian at 3.5m is above the road but within the
intersection zone.

**Object advancement:**

Instead of relying solely on the engine's `apply_candidate()` (which
operates on Thought Copies for projection and may zero the ego's velocity),
the visualiser independently advances every moving object by
`velocity × time_step` each tick. This ensures the scene stays visually live
regardless of the engine's selected action (which may be `stop` due to
collision avoidance).

---

## 5. The UI

### Controls panel

| Control | Action |
|---|---|
| **Step Once** | Advance one tick (engine decide + scene advance + concept eval + render) |
| **Play / Pause** | Toggle automatic stepping at the configured interval |
| **Reset** | Rebuild the world, engine, and deduction pipeline from scratch |
| **Show concept chain** | Enable/disable the concept overlay on the scene and the Concept Chain tab |
| **Promote STOPS_AT (active effect)** | Promote `STOPS_AT` to `active` (apply deduction effects in Thought Copies) or demote it back to `provisional` (read-only), recording version history via `ObjectBook.promote()`/`demote()` |
| **Speed slider** | Adjust step delay from 50 ms to 2000 ms |

### Tabbed panels

**Decision** — Shows the current Thought Engine trace:
- Mode, step number, finished flag, fail-safe message
- Budget (elapsed ms, limit, exhausted flag)
- The engine's reason for the selected action
- Selected action details (action_id, cost, violation, confidence)

**Concept Chain** — Shows the deduction pipeline state:
- The composition rule (STOPS_AT := APPROACHES ∧ BLOCKS)
- Match/no-match verdict for every concept in the chain
- The bound objects and their properties (id, class, position, relations)
- Why no match: when BLOCKS::L1 fails, the explanation shows which relation
  or property was missing
- Live `DecisionTrace["deductions"]` summary: match count, effects applied,
  current `STOPS_AT` status, and per-projection records
  (`s{step}p{pass} {action}: {concept} {objects}`, marking active effects with
  `→ WORLD UPDATED`)

**Candidates** — Lists every candidate action evaluated this tick:
- Action ID, feasibility status (FEASIBLE/REJECTED), cost, rejection reason
- The selected action is marked with `>>>`
- Fail-safe invocation (if triggered)
- Any induction records generated during the tick

### HUD bar (bottom of the scene canvas)

The scene canvas has a 130px HUD strip at the bottom showing:
- Title "ANYA — AV Corridor Deductive Reasoning"
- Step number, ego position, speed, mode
- Selected action with cost and violation
- Candidates count, decision latency, episodes, running/finished status

---

## 6. How a tick works

Each call to `AVSceneState.tick()` performs these steps in order:

```
1. Engine decides on current world state
   └─ ThoughtEngine.decide(world, profile)
   └─ Projects candidates on Thought Copies; each projected step advances
      step/timestamp before running the deduction cycle so record steps
      align with world.step, then returns DecisionTrace with candidates,
      selected action, budget, and deductions summary

2. Apply the selected action
   └─ apply_candidate(world, candidate_action(selected))
   └─ Sets velocity (move), zeros it (stop), rotates, or switches mode

3. Override zero velocity
   └─ If the ego's velocity is now zero, restore CRUISE_SPEED
   └─ Ensures the scene keeps moving even when the engine selects "stop"

4. Advance all objects
   └─ _advance_objects() moves every rigid body by v * dt
   └─ Lead vehicle, ego, and any other moving objects all advance

5. Re-evaluate the concept chain
   └─ build_deduction_bound() maps world objects to role slots
   └─ deduction.evaluate(bound) runs evaluate_concept_chain()

6. Render and update HUD
   └─ SceneRenderer draws the scene and concept overlay
   └─ _update_hud() populates the three tabbed panels
```

---

## 7. Key design notes

**Provisional deductions stay read-only.** A concept match only invokes
`profile.apply_deduction_effect()` when the concept is `active`
(human-promoted). `provisional` matches are still evaluated and recorded in
`WorldState.deductions` for observation, but they never mutate projected
objects, the real world, or sibling Thought Copies. The visualiser uses
`ObjectBook.promote()`/`demote()`, so every toggle appends a version-history
entry instead of silently editing status.

**Binding limits and truncation are explicit.** `max_deduction_bindings`
(default `256` permutations per concept per pass; `0` means unlimited) bounds
role-binding enumeration. If a concept's bindings are cut off, the engine
appends a `deduction_binding_truncated` step event and increments
`DecisionTrace["deductions"]["bindings_truncated"]`, so truncation is visible
rather than silent.

**Deduction observations persist but do not change state identity.**
`save_world()`/`load_world()` round-trip `WorldState.deductions` through JSON,
including in the Thought Copy records. `state_hash()` deliberately excludes
deduction records because they are derived observations; active deduction
effects that change object state or context still change the hash through
those canonical fields.

**Auto-composition is trace-only during projection by default.** The
visualiser composes `STOPS_AT` manually and leaves
`enable_auto_composition=False`. When enabled elsewhere,
`compose_concepts_from_matches()` receives `add_to_book=False` from the
engine: proposals stay `provisional` on
`DecisionTrace["deductions"]["auto_composed"]`, include a serializable
`definition`, and never mutate the shared `ObjectBook` until a human reviews
and commits them.

**Why the velocity override?** The engine's `apply_candidate()` selects
`stop(ego)` because it has the lowest cost (0.7500 vs 0.7558 for
`continue(ego)` when all candidates are FEASIBLE with zero violations).
This sets velocity to zero. Subsequent `continue` actions keep velocity at
zero. Without the override in step 3, the ego never moves. The override
decouples the display physics from the engine's cost-based selection — the
engine's decision is still shown honestly in the trace panels.

**Why a custom world?** `make_world()` from the AV domain places the ego at
`(0.0, 0.0)` which is already inside the intersection stop zone. The
visualiser needs the ego to start far left and approach the intersection, so
`_make_av_world()` builds a custom world from scratch via the AVReader.

**Derived spatiotemporal relations (no hardcoded injection).** The
intersection object (`intersection_viz`) lives directly inside the world
returned by `_make_av_world()`. On every projection step (and in
`build_deduction_bound()`), `AVProfile.derive_relations()` computes
`approaches`, `blocks`, and `hits` from actual object positions and
velocities. As the ego passes the intersection, `approaches` clears
automatically.

**No shared objects with the corridor pipeline.** The visualiser builds its
own world, engine, and deduction pipeline. It does not import from
`CorridorScenario` or `CorridorStepRecord`. This keeps the file
self-contained and easy to modify.

---

## 8. Extending the visualiser

### Adding a new concept to the chain

In `DeductionPipeline.__init__()`, teach a new concept with
`teach_instance()` and compose it into STOPS_AT or build a separate chain:

```python
# Teach SLOWS_FOR
slowing_car = _make_av_obj("slowing_teach", "car", ...)
taught_s = teach_instance(
    objects={"car": slowing_car, "intersection": inter},
    label="SLOWS_FOR", book=self.book, steps=[0, 1, 2],
)
# Then compose STOPS_AT from APPROACHES ∧ BLOCKS ∧ SLOWS_FOR
```

### Changing the scene layout

Modify `_make_av_world()`: adjust ego/lead/pedestrian positions, add more
vehicles, change velocities, or flip the signal state.

### Adding more visual overlays

Extend `SceneRenderer.render()` to draw new elements (lane-change arrows,
cross-traffic indicators, speed-limit signs).

### New UI panels

Add tabs to the `QTabWidget` in `AVDeductionVisualizer.__init__()` and
populate them in `_update_hud()`.

### Reviewing a trace proposal

If you later enable auto-composition, inspect
`DecisionTrace["deductions"]["auto_composed"]`. Each proposal carries a
serializable `definition`; after review, reconstruct it with
`Concept(**definition)` and add it to the book as `provisional` via
`book.add(...)`. Promote it with `book.promote(name, author=...)` only after
human approval, and demote with `book.demote(name, author=...)` when the
active effect should stop.
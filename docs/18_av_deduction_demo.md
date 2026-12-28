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
> `STOPS_AT` starts as `provisional` (read-only observation); toggling
> **Promote STOPS_AT (active effect)** promotes it to `active` so
> `AVProfile.apply_deduction_effect()` halts the ego and records
> `must_yield_to` inside the Thought Copy. Co-occurring shared-object matches
> can also be auto-proposed as `provisional` `AND` concepts via
> `compose_concepts_from_matches()` when `EngineConfig.enable_auto_composition=True`.
> Outside this visualiser, both flags default to `False`.

To run:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/visualize_av_deduction.py
```

Requires `pygame` and `PySide6`. The core engine, domain profiles, and
headless demos remain standard-library only.

Assumes you have read `01_introduction.md`, `02_architecture.md`,
`03_core_reference.md` (especially the `evaluate_concept_chain` and
`learn_instance` sections), and `17_corridor_demo.md`.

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
  (per-concept match status), **Candidates** (all evaluated actions with
  costs and violations).
- Play/Pause/Step/Reset controls and speed slider.

---

## 2. Architecture — four classes

The visualiser is built from four classes, each with a single responsibility:

| Class | File location | Role |
|---|---|---|
| `DeductionPipeline` | `demos/visualize_av_deduction.py` | Teaches APPROACHES and BLOCKS via `teach_instance()`, composes STOPS_AT from them, and evaluates the chain against live scene objects |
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
   └─ Returns DecisionTrace with candidates, selected action, budget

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
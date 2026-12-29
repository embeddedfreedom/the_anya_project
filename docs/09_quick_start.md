> Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
> This program is free software: you can redistribute it and/or modify
> it under the terms of the GNU General Public License as published by
> the Free Software Foundation, either version 3 of the License, or
> (at your option) any later version.
# 09 — Quick Start

Your first thirty minutes with ANYA. No AI background required.

This document walks you through running ANYA for the first time, reading the
output, and making your first small change. Every command is copy-pasteable
and every line of output is explained.

**Domain maturity:** The domain profiles used in this quick start (chess,
maze, AV, tic-tac-toe) are **reference implementations** created to prove
ANYA's domain-neutrality. They are **not hardened production systems** — the
core engine (`core/`) is the hardened component, and each `domains/<name>/`
is a proof-of-concept showing how the same five blocks apply to a different
problem area.

---

## What you need

- Python 3.10 or later
- A terminal
- About five minutes

No packages to install for the core engine, domain models, terrain demo, or
corridor pipeline demo — ANYA uses only the Python standard library. (The
optional GUI visualizers, such as `visualize_maze.py`,
`visualize_corridor.py`, and `visualize_av_deduction.py`, require `pygame`
and `PySide6`.)

---

## Step 1 — Clone and run (2 minutes)

```bash
cd /path/to/your/anya/repository
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py chess
```

You should see output like this:

```
==================================================================
DecisionTrace trace_chess_0  domain=chess  mode=normal
==================================================================

Working memory (5 objects):
  wp_e2 (salience=0.90, pinned=ego)
  wp_d2 (salience=0.85, pinned=ego)
  bk_e8 (salience=0.65, pinned=goal-relevant)
  bq_d8 (salience=0.60)
  wr_a1 (salience=0.45)

Candidates in normal mode (20 evaluated):
  move(e2-e4)            FEASIBLE  violation=0.000000  cost=0.120  ← SELECTED
  move(d2-d4)            FEASIBLE  violation=0.000000  cost=0.150
  move(Nb1-c3)           FEASIBLE  violation=0.000000  cost=0.180
  move(Ng1-f3)           FEASIBLE  violation=0.000000  cost=0.190
  move(c2-c4)            FEASIBLE  violation=0.000000  cost=0.210
  ...

SELECTED: move(e2-e4)  (mode=normal)
  reason: lowest cost among feasible candidates
Final mode: normal
Budget: projections=20, elapsed_ms=4.1, exhausted=False
Fail-safe: not invoked
```

`PYTHONDONTWRITEBYTECODE=1` prevents `__pycache__` creation (cleaner
repository). `PYTHONPATH=.` tells Python to import `core/` and `domains/`
from the current directory.

---

## Step 2 — What just happened (plain English)

ANYA ran the **chess domain** through its **five-block decision cycle**:

| Block | What it did | What you saw |
|-------|-------------|--------------|
| 1 Reader | Turned the raw FEN string into `Object` records (one per piece). | "Working memory" listing pieces like `wp_e2`. |
| 2 Object Book | Matched each object against known concepts (e.g. "white pawn"). | Each piece classified as `KNOWN` with a concept match. |
| 3 Thought Copy | Made private deep copies of the world to simulate each move safely. | Not visible in output — happens inside the engine. |
| 4 Thought Engine | Generated candidate moves, projected each forward, evaluated constraints, picked the best. | "Candidates in normal mode (20 evaluated)" and the `SELECTED` line. |
| 5 Memory & Teaching | Stored an episode of the decision so ANYA can remember it later. | Not visible in output — stored in memory. |

---

## Step 3 — Read the DecisionTrace

The DecisionTrace is ANYA's explainable output. Here is how to read it:

```
DecisionTrace trace_chess_0  domain=chess  mode=normal
```

- **trace_chess_0** — a unique identifier for this decision.
- **domain=chess** — which domain made the decision.
- **mode=normal** — the operating mode (`normal` for chess).

```
Working memory (5 objects):
  wp_e2 (salience=0.90, pinned=ego)
```

- Objects admitted to working memory (capacity 7). Ego and goal-relevant
  objects are pinned.

```
Candidates in normal mode (20 evaluated):
  move(e2-e4)            FEASIBLE  violation=0.000000  cost=0.120  ← SELECTED
```

- Each candidate action is evaluated. `FEASIBLE` means it passed hard
  constraints. `cost` is lower = better. `← SELECTED` marks the winner.

```
SELECTED: move(e2-e4)  (mode=normal)
  reason: lowest cost among feasible candidates
```

- The chosen action and why.

```
Final mode: normal
Budget: projections=20, elapsed_ms=4.1, exhausted=False
Fail-safe: not invoked
```

- `Final mode` — the mode the decision ended in.
- `projections=20` — how many Thought Copy projections were run.
- `elapsed_ms=0.8` — how long thinking took.
- `exhausted=False` — the think-time budget was not used up.
- `Fail-safe: not invoked` — no emergency fallback was needed.

---

## Step 4 — Start the other domain models and demos

ANYA ships with multiple runnable domain models and demos on `master`:

### 1. Terrain bucket demo (one-shot shape teaching)

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/terrain_bucket_demo.py
```

Demonstrates classical shape signatures (Fourier + Hu + curvature), Unknown Bucket clustering, and one-shot rule teaching for `mountain`.

### 2. Corridor end-to-end pipeline demo (full five-block loop)

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/corridor_pipeline_demo.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/corridor_pipeline_demo.py --scenario overtaking
```

Runs a small corridor fixture through the complete loop: reader → Object Book
classification → tracker → ThoughtEngine decision → action applied → agents
and world time advanced → next frame. Selectable presets are `baseline`,
`intersection`, `blocked_lane`, `overtaking`, and `unavoidable`; reachable
scenarios run until the ego reaches its destination (x=80m). It is a teaching
fixture, not a fifth reference domain. Signal precedence: a red signal
controlling ANYA is always a hard stop, even if crossing traffic runs its own
red light; cross-traffic signals never override the ego signal. See
[`17_corridor_demo.md`](17_corridor_demo.md) for the full walkthrough,
including how the world is built and how to add new scenarios.

### 3. GUI visualizers (optional)

Requires `pygame` and `PySide6`.

Corridor pipeline visualizer (live classification, candidates, scenario
selector, intersections / lane changes / collision risk / fail-safe, and
unknown objects):

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/visualize_corridor.py --scenario intersection
```

AV deductive reasoning visualizer (intersection scene with live concept
chain evaluation — APPROACHES ∧ BLOCKS → STOPS_AT — decision trace,
candidates panel, and per-tick deduction overlay):

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/visualize_av_deduction.py
```

AV deduction headless demo (same deduction chain, outputs to terminal
and saves frames to `demos/frames/`; no window and no PySide6 needed —
pygame only rasterises the PNG frames):

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/visualize_deduction_headless.py
```

AV deduction pygame visualizer (same deduction chain, pygame-only GUI —
no PySide6 required):

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/visualize_deduction_pygame.py
```

Maze visualizer:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 domains/maze/visualiser/visualize_maze.py
```

### 4. Run any domain model directly (`chess`, `maze`, `tictactoe`, `av`)

Every domain exposes `PROFILE` and `make_world()` so you can run a decision cycle directly through `ThoughtEngine`:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -c "
from core.engine import EngineConfig, ThoughtEngine
from core.memory import MemorySystem
from trace.log import print_trace
from domains.chess import PROFILE, make_world  # or domains.maze / domains.tictactoe

engine = ThoughtEngine(PROFILE, MemorySystem(), EngineConfig(horizon=2, max_projections=200))
trace = engine.decide(make_world(), PROFILE, trace_id='quick_demo')
print_trace(trace)
"
```

For the continuous autonomous-vehicle profile (`domains.av`), pass a scene to `make_world(vehicles=[...])` with an `"ego"` vehicle dictionary (see `domains/av/config.py`).

### 5. Run any domain with `run_domain.py` (simpler alternative)

Instead of the inline Python above, use the `run_domain.py` entry point — one command per domain:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py chess
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py maze
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py tictactoe
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py av
```

Optional flags:

- `--horizon N` — look-ahead horizon in plies (default `2`).
- `--max-projections N` — cap on Thought Copy projections (default `200`).
- `--trace-id ID` — identifier stamped on the `DecisionTrace` (default `run_domain`).

Example with custom horizon:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py chess --horizon 3 --max-projections 100
```

---

## Step 5 — Run the tests

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest discover -s tests -t .
```

All tests pass on `master`.

You can also run an individual domain's tests:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest tests.domains.test_chess -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest tests.domains.test_maze tests.test_maze -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest tests.domains.test_tictactoe -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest tests.test_e2e_pipeline -v
```

---

## Step 6 — Make your first small change

Edit a constraint weight in the chess domain to see how it changes the decision:

1. Open `domains/chess/constraints.py`.
2. Find a constraint like `c_center_control` or `c_development` and change its `weight` (e.g. `0.5` → `1.5`).
3. Re-run:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py chess
```

4. Compare the `cost` values and the `SELECTED` action before and after.

The engine re-evaluates every constraint with the new weight, so a heavier
center-control weight makes center-square candidates more attractive and may
change which opening move is selected.

---

## Step 7 — Where to go next

| Goal | Document |
|------|----------|
| Install on a new machine | `10_installation.md` |
| Fix an error or unexpected behavior | `11_troubleshooting.md` |
| Understand the architecture | `02_architecture.md` |
| Chess domain walkthrough | `05_chess_example.md` |
| Maze domain walkthrough | `06_maze_example.md` |
| Terrain bucket demo walkthrough | `07_terrain_example.md` |
| Tic-tac-toe domain walkthrough | `15_ttt_example.md` |
| Write your own domain | `04_building_a_domain.md` |
| Look up a class or function | `03_core_reference.md` |
| Quick definitions | `08_glossary.md` |
| Architecture diagrams | `14_diagrams.md` |
| Performance and scaling | `13_performance.md` |
| Common questions | `12_faq.md` |

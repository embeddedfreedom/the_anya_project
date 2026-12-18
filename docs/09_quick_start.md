<!--
  Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
  This program is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.
-->
# 09 — Quick Start

Your first thirty minutes with ANYA. No AI background required.

This document walks you through running ANYA for the first time, reading the
output, and making your first small change. Every command is copy-pasteable
and every line of output is explained.

---

## What you need

- Python 3.11 or later
- A terminal
- About five minutes

No packages to install for the core engine, domain models, or terrain demo — ANYA uses only the Python standard library. (Only the optional GUI visualizer `visualize_maze.py` requires `pygame` and `PySide6`.)

---

## Step 1 — Clone and run (2 minutes)

```bash
cd /path/to/your/anya/repository
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 main.py
```

You should see output like this:

```
==================================================================
ANYA sanity test: scheduling domain
==================================================================

Recognition (Block 1 -> Block 2):
  job_01   status=scheduled
  job_02   status=scheduled
  job_03   status=scheduled

Schedule:
  job_01   R1  t=0..3  deadline t=4  status=scheduled
  job_02   R2  t=0..2  deadline t=3  status=scheduled
  job_03   R1  t=3..6  deadline t=7  status=scheduled

==================================================================
DecisionTrace trace_scenario_1  domain=scheduling  mode=normal
==================================================================

Working memory (3 objects): job_01, job_02, job_03
Candidates in normal mode (4 evaluated):
  reassign_job_01  FEASIBLE  violation=0.000000  cost=0.120000  ← SELECTED
  ...

SELECTED: reassign_job_01  (mode=normal)
  reason: lowest cost among feasible candidates
Final mode: normal
Budget: projections=4, elapsed_ms=0.8, exhausted=False
Fail-safe: not invoked
```

`PYTHONDONTWRITEBYTECODE=1` prevents `__pycache__` creation (cleaner
repository). `PYTHONPATH=.` tells Python to import `core/` and `domains/`
from the current directory.

---

## Step 2 — What just happened (plain English)

ANYA ran the **scheduling domain** through its **five-block decision cycle**:

| Block | What it did | What you saw |
|-------|-------------|--------------|
| 1 Reader | Turned the raw scheduling input into `Object` records (jobs, resources). | The "Recognition" section listing job_01, job_02, job_03. |
| 2 Object Book | Matched each object against known concepts (e.g. "at-risk job", "job"). | Each job classified as `scheduled` with a concept match. |
| 3 Thought Copy | Made a private deep copy of the world so it could simulate changes safely. | Not visible in output — happens inside the engine. |
| 4 Thought Engine | Generated candidate actions, projected each forward, evaluated constraints, picked the best. | "Candidates in normal mode (4 evaluated)" and the `SELECTED` line. |
| 5 Memory & Teaching | Stored an episode of the decision so ANYA can remember it later. | Not visible in output — stored in memory. |

---

## Step 3 — Read the DecisionTrace

The DecisionTrace is ANYA's explainable output. Here is how to read it:

```
DecisionTrace trace_scenario_1  domain=scheduling  mode=normal
```

- **trace_scenario_1** — a unique identifier for this decision.
- **domain=scheduling** — which domain made the decision.
- **mode=normal** — the operating mode (normal / recovery / emergency_stop).

```
Working memory (3 objects): job_01, job_02, job_03
```

- Objects admitted to working memory (capacity 7). Ego and goal-relevant
  objects are pinned.

```
Candidates in normal mode (4 evaluated):
  reassign_job_01  FEASIBLE  violation=0.000000  cost=0.120000  ← SELECTED
```

- Each candidate action is evaluated. `FEASIBLE` means it passed hard
  constraints. `cost` is lower = better. `← SELECTED` marks the winner.

```
SELECTED: reassign_job_01  (mode=normal)
  reason: lowest cost among feasible candidates
```

- The chosen action and why.

```
Final mode: normal
Budget: projections=4, elapsed_ms=0.8, exhausted=False
Fail-safe: not invoked
```

- `Final mode` — the mode the decision ended in.
- `projections=4` — how many Thought Copy projections were run.
- `elapsed_ms=0.8` — how long thinking took.
- `exhausted=False` — the think-time budget was not used up.
- `Fail-safe: not invoked` — no emergency fallback was needed.

---

## Step 4 — Start the other domain models and demos

ANYA ships with multiple runnable domain models and demos on `master`:

### 1. Terrain bucket demo (one-shot shape learning)

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/terrain_bucket_demo.py
```

Demonstrates classical shape signatures (Fourier + Hu + curvature), Unknown Bucket clustering, and one-shot rule teaching for `mountain`.

### 2. Maze GUI visualizer (optional)

Requires `pygame` and `PySide6`:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 visualize_maze.py
```

### 3. Run any domain model directly (`chess`, `maze`, `tictactoe`, `go`, `av`)

Every domain exposes `PROFILE` and `make_world()` so you can run a decision cycle directly through `ThoughtEngine`:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -c "
from core.engine import EngineConfig, ThoughtEngine
from core.memory import MemorySystem
from trace.log import print_trace
from domains.chess import PROFILE, make_world  # or domains.maze / domains.tictactoe / domains.go

engine = ThoughtEngine(PROFILE, MemorySystem(), EngineConfig(horizon=2, max_projections=200))
trace = engine.decide(make_world(), PROFILE, trace_id='quick_demo')
print_trace(trace)
"
```

For the continuous autonomous-vehicle profile (`domains.av`), pass a scene to `make_world(vehicles=[...])` with an `"ego"` vehicle dictionary (see `domains/av/config.py`).

### 4. Run any domain with `run_domain.py` (simpler alternative)

Instead of the inline Python above, use the `run_domain.py` entry point — one command per domain:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py chess
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py maze
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py tictactoe
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py go
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py av
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py scheduling
```

Optional flags:

- `--horizon N` — look-ahead horizon in plies (default `2`).
- `--max-projections N` — cap on Thought Copy projections (default `200`).
- `--trace-id ID` — identifier stamped on the `DecisionTrace` (default `run_domain`).

Example with custom horizon:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py chess --horizon 3
```

---

## Step 5 — Run the full test suite

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest discover -s tests -t .
```

Success prints `Ran 168 tests in X.XXXs` followed by `OK`.

You can also run an individual domain's tests:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest tests.domains.test_chess -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest tests.domains.test_maze tests.test_maze -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest tests.domains.test_tictactoe tests.domains.test_scheduling -v
```

---

## Step 6 — Make your first small change

Edit a constraint weight in the scheduling domain to see how it changes the
decision:

1. Open `domains/scheduling/constraints.py`.
2. Find a constraint like `deadline` and change its `weight` (e.g. `0.7` →
   `1.5`).
3. Re-run:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 main.py
```

4. Compare the `cost` values and the `SELECTED` action before and after.

The engine re-evaluates every constraint with the new weight, so a heavier
deadline weight makes deadline-related candidates more expensive and may
change which action is selected.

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
| Write your own domain | `04_building_a_domain.md` |
| Look up a class or function | `03_core_reference.md` |
| Quick definitions | `08_glossary.md` |
| Architecture diagrams | `14_diagrams.md` |
| Performance and scaling | `13_performance.md` |
| Common questions | `12_faq.md` |

> Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
> This program is free software: you can redistribute it and/or modify
> it under the terms of the GNU General Public License as published by
> the Free Software Foundation, either version 3 of the License, or
> (at your option) any later version.
# 10 — Installation & Setup

How to get ANYA running on your machine, verify it works, and keep it
running. No external packages are required.

**Domain maturity:** The domain profiles (chess, maze, AV, tic-tac-toe) are
**reference implementations** created to prove ANYA's domain-neutrality. They
are **not hardened production systems** — the core engine (`core/`) is the
hardened component, and each `domains/<name>/` is a proof-of-concept.

---

## Prerequisites

| Requirement | Minimum | Notes |
|-------------|---------|-------|
| Python | 3.11 | Checked with `python3 --version` |
| Operating system | Linux, macOS, Windows | Pure Python; no C extensions |
| Memory | ~50 MB | Tiny runtime footprint |
| Disk | ~20 MB | Repository checkout only |
| Network | None | No downloads or pip installs required |

ANYA's core engine, domain profiles, terrain demo, and corridor pipeline demo are dependency-free: they import only the Python standard library. (Only the optional GUI visualizers `visualize_maze.py`, `visualize_corridor.py`, and `visualize_av_deduction.py` require `pygame` and `PySide6`.)

---

## Step 1 — Get the code

```bash
git clone <repository-url> anya
cd anya
git checkout master
```

If you already have the repository:

```bash
git checkout master
git pull
```

`master` contains the core, all domains (chess, maze, AV, and tic-tac-toe), the terrain bucket demo (`demos/terrain_bucket_demo.py`), the corridor pipeline demo (`demos/corridor_pipeline_demo.py`), the optional visualizers (`demos/visualize_corridor.py`, `demos/visualize_av_deduction.py`, `domains/maze/visualiser/visualize_maze.py`), and all documentation. For the deductive world-interaction extension described in §28.7, use branch `deduction_world_interaction`.

---

## Step 2 — Verify Python

```bash
python3 --version
```

You need Python 3.11+. If you get a lower version, install a newer Python
from python.org or your package manager (e.g. `apt install python3` on
Debian/Ubuntu, `brew install python` on macOS).

---

## Step 3 — Run the sanity test

From the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py chess
```

Success looks like:

```
DecisionTrace trace_chess_0  domain=chess  mode=normal
...
SELECTED: move(e2-e4)  (mode=normal)
...
```

`PYTHONPATH=.` tells Python to import `core/` and `domains/` from the
current directory. `PYTHONDONTWRITEBYTECODE=1` prevents `__pycache__`
creation (cleaner repository).

If you see a traceback or an error, see `11_troubleshooting.md`.

---

## Step 4 — Run the full test suite

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest discover -s tests -t .
```

Success prints `Ran 245 tests in X.XXXs` followed by `OK`.
All 245 tests pass on `deduction_world_interaction` (`219` on `inductive_generalisation`, `197` on `master`). If any test fails, see
`11_troubleshooting.md`.

---

## Step 5 — Verify a domain directly

Any domain that exposes a `make_world()` and a `PROFILE` can be exercised
through `ThoughtEngine`. The chess domain is the built-in entry point:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -c "
from core.book import ObjectBook
from core.copy import WorldState
from core.engine import EngineConfig, ThoughtEngine
from core.memory import MemorySystem
from domains.chess import PROFILE, make_book, make_world
from trace.log import print_trace

world = make_world()
book = make_book()
memory = MemorySystem()
engine = ThoughtEngine(
    PROFILE, memory, EngineConfig(horizon=2, max_projections=100)
)
trace = engine.decide(world, PROFILE, trace_id='quick_check')
print_trace(trace)
print('SELECTED:', trace.get('selected'))
"
```

You should see a `DecisionTrace` with a `SELECTED` action.

---

## Step 6 — Optional: virtual environment (recommended)

To isolate ANYA from your system Python:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py chess
```

No `pip install` is needed inside the virtual environment either.

---

## Keeping ANYA updated

```bash
git checkout master
git pull
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest discover -s tests -t .
```

Always run the test suite after pulling to confirm nothing regressed.

<!--
  Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
  This program is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.
-->
# ANYA

Python 3.11+ implementation of the domain-neutral classical-recognition
framework specified in [ANYA_FOUNDATION.md](ANYA_FOUNDATION.md).

Documentation lives under [`docs/`](docs/README.md):

- [`docs/01_introduction.md`](docs/01_introduction.md) — what ANYA is, its philosophy, the five blocks
- [`docs/02_architecture.md`](docs/02_architecture.md) — block-by-block architecture tour with diagrams
- [`docs/03_core_reference.md`](docs/03_core_reference.md) — module-by-module API reference for `core/`
- [`docs/04_building_a_domain.md`](docs/04_building_a_domain.md) — step-by-step guide to writing a new domain
- [`docs/05_chess_example.md`](docs/05_chess_example.md) — chess domain walkthrough (`domains/chess/`)
- [`docs/06_maze_example.md`](docs/06_maze_example.md) — maze domain walkthrough (`domains/maze/`)
- [`docs/07_terrain_example.md`](docs/07_terrain_example.md) — terrain bucket demo walkthrough (`demos/terrain_bucket_demo.py`)
- [`docs/08_glossary.md`](docs/08_glossary.md) — plain-English definitions
- [`docs/09_quick_start.md`](docs/09_quick_start.md) — your first thirty minutes
- [`docs/10_installation.md`](docs/10_installation.md) — install, verify, run tests
- [`docs/11_troubleshooting.md`](docs/11_troubleshooting.md) — symptoms, causes, fixes
- [`docs/12_faq.md`](docs/12_faq.md) — frequently asked questions
- [`docs/13_performance.md`](docs/13_performance.md) — cost model, tuning, scaling
- [`docs/14_diagrams.md`](docs/14_diagrams.md) — architecture and data-flow diagrams

## Principles

- No neural networks, LLMs, learned embeddings, or gradient training.
- Objects carry explicit `domain_state` and travel with thought.
- Every decision emits an explainable `DecisionTrace`.
- The core is domain-neutral; chess and maze are full showcases. AV and tic-tac-toe are lightweight reference profiles (no dedicated docs or test suites yet).
  **Important:** All domain profiles (chess, maze, AV, tic-tac-toe) are reference implementations
  created to prove ANYA's domain-neutrality — they are **not hardened production domains**.
  The core engine (`core/`) is the hardened, domain-neutral component; each `domains/<name>/`
  is a proof-of-concept showing how the same five blocks can be applied to a different problem area.
- Python standard library first.
- **Learning is symbolic and immediate:** ANYA learns from its own decisions — a move that
  leads to failure (fail_safe) gets a hazard penalty so it's avoided next time in the same
  position; a move that reaches the goal efficiently gets a benefit so it's preferred.
  Old lessons persist as unused but retained — they decay but are never deleted unless
  repeatedly contradicted by successes. No gradients, no neural networks.

## Project layout

```text
├── core/                 # domain-neutral records and blocks (Blocks 1-5)
│   ├── object.py         # Object record (§16)
│   ├── profile.py        # DomainProfile contract (§4.1, §10)
│   ├── reader.py         # Block 1 perception plugin contract (§5.1)
│   ├── signature.py      # Block 1 signatures, extraction, hashes (§11)
│   ├── tracking.py       # Block 1 tracks, permanence, agent ids (§7.2)
│   ├── book.py           # Block 2 Object Book (§6)
│   ├── copy.py           # Block 3 WorldState, Thought Copy (§7.1)
│   ├── relations.py      # Block 3 derived relations (§7.3)
│   ├── engine.py         # Block 4 Thought Engine decision cycle (§8)
│   ├── goal.py           # Goal record (§13)
│   ├── constraint.py     # Constraint record (§14)
│   ├── mode.py           # Mode record and mode graph (§18.3)
│   ├── errors.py         # error hierarchy (§9.9)
│   ├── policy.py         # §8.5 agent policy / prediction
│   ├── memory.py         # §9.1-9.4 episodes, index, Unknown Bucket
│   ├── learner.py        # §9.7 autonomous classical learning
│   ├── teacher.py        # §9.5-9.6 one-shot rule teaching
│   └── persistence.py    # §9.8 atomic save/load with corruption detection
├── domains/              # domain profiles (reference implementations — proof-of-concept, not hardened)
│   ├── chess/            # chess domain profile (full showcase)
│   ├── maze/             # maze navigation profile (full showcase, spaciotemporal physics first)
│   ├── av/               # reference profile (autonomous vehicle, now with working collision, speed, traffic-light, comfort constraints)
│   └── tictactoe/        # lightweight stub / reference profile
├── demos/
│   └── terrain_bucket_demo.py  # Unknown Bucket + one-shot teaching demo
├── docs/                 # documentation (see list above)
├── trace/
│   └── log.py            # DecisionTrace renderer
├── config/
│   └── settings.py       # framework defaults
├── tests/                # unit tests (168 tests)
├── domains/maze/visualiser/visualize_maze.py  # optional pygame + OpenGL maze visualizer
└── ANYA_FOUNDATION.md    # authoritative specification
```

## Current status (`master`)

**Implemented:**

- **All five core blocks** — reader (`reader.py`, `signature.py`, `tracking.py`),
  Object Book (`book.py`), Thought Copy (`copy.py`, `relations.py`), Thought
  Engine (`engine.py`, `goal.py`, `constraint.py`, `mode.py`, `policy.py`),
  Memory & Teaching (`memory.py`, `teacher.py`, `learner.py`, `persistence.py`,
  `errors.py`).
- **Chess domain** — implemented under `domains/chess/`:
  FEN reader, piece objects, legal move generation (castling, en passant,
  promotion), king-safety legality, hard/soft constraints (including material,
  check, piece safety, center control, and development), single mode
  (`normal`), `game_over` fail-safe, `DecisionTrace` output.
  **Reference implementation — proves domain-neutrality, not a hardened chess engine.**
- **Maze domain** — implemented under `domains/maze/`:
  grid reader, wall/exit/agent objects, BFS-based shortest-path distance,
  `explore` mode, `freeze_at_position` fail-safe, plus an optional GUI
  visualizer (`domains/maze/visualiser/visualize_maze.py`, requires `pygame` and `PyOpenGL`).
  **Reference implementation — proves domain-neutrality, not a hardened navigation system.**
- **Terrain bucket demo** — `demos/terrain_bucket_demo.py`:
  classical shape signatures (Fourier + Hu + curvature) + Unknown Bucket
  clustering + one-shot teacher rule for terrain shapes.
- **Reference profiles** — AV (`domains/av/`), tic-tac-toe (`domains/tictactoe/`): lightweight stubs with reader, objects, actions, constraints, modes, fail-safe, and `DomainProfile`. AV includes working collision avoidance, speed limit, traffic light, and comfort constraints. Minimal compared to the full showcases (`chess`, `maze`). Tic-tac-toe has a walkthrough in `docs/15_ttt_example.md`.
  **Reference implementations — proves domain-neutrality, not hardened production systems.**

**Forbidden approaches (never used):** neural networks, LLMs, embeddings,
gradient training, minimax/alpha-beta, transposition tables, iterative
deepening, opening books, endgame tablebases, self-play tuned evaluation,
learned/neural policies.

## Run

Run any domain directly (chess, maze, tictactoe, av):

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py chess
```

Terrain bucket one-shot teaching demo:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/terrain_bucket_demo.py
```

Maze visualizer (optional; requires `pygame` and `PySide6`):

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 domains/maze/visualiser/visualize_maze.py
```

See [`docs/09_quick_start.md`](docs/09_quick_start.md) for running `ThoughtEngine` across all domain profiles (`chess`, `maze`, `tictactoe`, `av`).

## Test

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest discover -s tests -t .
```

All 168 tests pass on `master`.

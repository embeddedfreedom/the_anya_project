<!--
  Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
  This program is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.
-->
# ANYA — Amodal Networked Yield Architecture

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
- The core is domain-neutral; chess, maze, AV, Go, tic-tac-toe, and scheduling are reference profiles.
- Python standard library first.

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
├── domains/              # domain profiles
│   ├── scheduling/       # non-physical reference profile (§18.6)
│   ├── chess/            # chess domain profile
│   ├── maze/             # maze navigation profile (spaciotemporal physics first)
│   ├── go/               # reference profile
│   ├── av/               # reference profile (autonomous vehicle)
│   └── tictactoe/        # reference profile
├── demos/
│   └── terrain_bucket_demo.py  # Unknown Bucket + one-shot teaching demo
├── docs/                 # documentation (see list above)
├── trace/
│   └── log.py            # DecisionTrace renderer
├── config/
│   └── settings.py       # framework defaults
├── tests/                # unit tests (168 tests)
├── main.py               # scheduling sanity entry point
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
- **Scheduling sanity slice** — reader → Object Book symbolic path → Thought
  Copy → engine → trace → commit. Entry point: `python3 main.py`.
- **Chess domain** — implemented under `domains/chess/`:
  FEN reader, piece objects, legal move generation (castling, en passant,
  promotion), king-safety legality, hard/soft constraints (including material,
  check, piece safety, center control, and development), single mode
  (`normal`), `game_over` fail-safe, `DecisionTrace` output.
- **Maze domain** — implemented under `domains/maze/`:
  grid reader, wall/exit/agent objects, BFS-based shortest-path distance,
  `explore` mode, `freeze_at_position` fail-safe, plus an optional GUI
  visualizer (`domains/maze/visualiser/visualize_maze.py`, requires `pygame` and `PyOpenGL`).
- **Terrain bucket demo** — `demos/terrain_bucket_demo.py`:
  classical shape signatures (Fourier + Hu + curvature) + Unknown Bucket
  clustering + one-shot teacher rule for terrain shapes.
- **Reference profiles** — AV (`domains/av/`), Go (`domains/go/`),
  tic-tac-toe (`domains/tictactoe/`), each with reader, objects, actions,
  constraints, modes, fail-safe, and `DomainProfile`.

**Forbidden approaches (never used):** neural networks, LLMs, embeddings,
gradient training, minimax/alpha-beta, transposition tables, iterative
deepening, opening books, endgame tablebases, self-play tuned evaluation,
learned/neural policies.

## Run

Scheduling sanity entry point:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 main.py
```

Terrain bucket one-shot teaching demo:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/terrain_bucket_demo.py
```

Maze visualizer (optional; requires `pygame` and `PySide6`):

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 domains/maze/visualiser/visualize_maze.py
```

See [`docs/09_quick_start.md`](docs/09_quick_start.md) for running `ThoughtEngine` across all domain profiles (`chess`, `maze`, `tictactoe`, `av`, `go`).

## Test

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest discover -s tests -t .
```

All 168 tests pass on `master`.

> Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
> This program is free software: you can redistribute it and/or modify
> it under the terms of the GNU General Public License as published by
> the Free Software Foundation, either version 3 of the License, or
> (at your option) any later version.

# ANYA

Python 3.10+ implementation of the domain-neutral classical-recognition
framework specified in [ANYA_FOUNDATION.md](ANYA_FOUNDATION.md).

> **Showcase project:** ANYA is a reference showcase for a deterministic,
> classical-symbolic agent architecture. It is not a research paper, a
> production system, or a claim of state-of-the-art AI performance.

## Architecture

![ANYA architecture diagram — the five blocks: Object Reader, Object Book, Thought Copy, Thought Engine, and Memory & One-Shot Teaching](docs/anya_architecture.png)

*The five blocks and their data flow. 

## What this is

- A readable, domain-neutral showcase of the five-block ANYA architecture:
  Reader, Object Book, Thought Copy, Thought Engine, and Memory/Teaching.
- A deterministic symbolic-agent sandbox with explicit object state,
  multi-step projection on copied worlds, constraints, goals, modes, fail-safe
  handling, and structured `DecisionTrace` output.
- Four reference domain profiles (`chess`, `maze`, `av`, `tictactoe`), a
  terrain one-shot teaching demo, a corridor end-to-end pipeline demo and
  visualiser, optional visualisers, and unit tests.
- A teaching and portfolio codebase: the core uses the Python standard library
  first, with optional PySide6 + pygame visualisers.

## What this is not

- **Not a research contribution.** The architecture integrates classical
  symbolic techniques; it makes no novelty or benchmark claim.
- **Not production software.** Domain profiles are proof-of-concept reference
  implementations, not hardened chess, navigation, or autonomous-vehicle systems.
- **Not a self-learning system.** ANYA does not automatically improve from
  experience or modify behavior. Improvements require human edits to domain
  code or explicit one-shot teaching.
- **Not a replacement for search-based planners, ML, or LLM systems.** It is a
  bounded showcase of deterministic, explainable symbolic reasoning.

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
- [`docs/15_ttt_example.md`](docs/15_ttt_example.md) — tic-tac-toe domain walkthrough (`domains/tictactoe/`)
- [`docs/16_anya_for_mdcs_engineers.md`](docs/16_anya_for_mdcs_engineers.md) — ANYA for MDCS engineers
- [`docs/17_corridor_demo.md`](docs/17_corridor_demo.md) — corridor end-to-end pipeline walkthrough, world building, and scenario extension guide
- [`docs/18_av_deduction_demo.md`](docs/18_av_deduction_demo.md) — AV corridor deductive reasoning visualiser walkthrough, concept chain evaluation, and scene architecture

## Principles

- No neural networks, LLMs, learned embeddings, or gradient training.
- Objects carry explicit `domain_state` and travel with thought.
- Every decision emits an explainable `DecisionTrace`.
- The core is domain-neutral; chess and maze are full showcases, while AV and tic-tac-toe are lightweight reference profiles.
  **Important:** All domain profiles (chess, maze, AV, tic-tac-toe) are reference implementations
  created to demonstrate ANYA's domain-neutrality — they are **not production domains**.
  The core engine (`core/`) is the reusable, domain-neutral showcase component; each `domains/<name>/`
  is a proof-of-concept showing how the same five blocks can be applied to a different problem area.
- Python standard library first.
- **ANYA does NOT self-learn.** It makes decisions based only on rules you write. It does not improve through experience, does not adapt to new domains automatically, and does not learn from its mistakes. It logs discrepancies (misclassifications, wrong predictions, rejected rules, fail-safes) for human review, and every improvement requires you to manually edit domain code or teach a concept.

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
│   ├── teacher.py        # §9.5-9.6 one-shot rule teaching
│   ├── generalize.py     # §28 inductive generalisation (multi-object LGG, layers)
│   └── persistence.py    # §9.8 atomic save/load with corruption detection
├── domains/              # reference domain profiles (not production systems)
│   ├── chess/            # chess domain profile (full showcase)
│   │   └── visualiser/visualize_chess.py  # optional PySide6 + pygame visualiser
│   ├── maze/             # maze navigation profile (full showcase, spatiotemporal physics)
│   │   └── visualiser/visualize_maze.py   # optional PySide6 + pygame visualiser
│   ├── av/               # reference profile (autonomous vehicle with collision, speed, traffic-light, and comfort constraints)
│   │   └── visualiser/visualize_av.py     # optional PySide6 + pygame visualiser
│   └── tictactoe/        # lightweight stub / reference profile
├── demos/
│   ├── corridor_pipeline_demo.py  # scenario presets; runs to destination (headless)
│   ├── visualize_corridor.py      # optional PySide6 + pygame corridor visualiser
│   ├── visualize_av_deduction.py          # optional AV corridor + deductive concept chain visualiser (PySide6+pygame)
│   ├── visualize_deduction_headless.py    # same deduction chain, terminal report + PNG frames (pygame rasteriser, no PySide6)
│   ├── visualize_deduction_pygame.py      # same deduction chain, pygame-only GUI (no PySide6)
│   ├── visualize_concept_interaction.py   # optional composition reasoning visualiser
│   └── terrain_bucket_demo.py             # Unknown Bucket + one-shot teaching demo
├── docs/                 # documentation (see list above)
├── trace/
│   └── log.py            # DecisionTrace renderer
├── config/
│   └── settings.py       # framework defaults
├── tests/                # unit tests (245 tests)
└── ANYA_FOUNDATION.md    # design specification and rationale
```

## Current status (`master`)

**Implemented:**

- **All five core blocks** — reader (`reader.py`, `signature.py`, `tracking.py`),
  Object Book (`book.py`), Thought Copy (`copy.py`, `relations.py`), Thought
  Engine (`engine.py`, `goal.py`, `constraint.py`, `mode.py`, `policy.py`),
  Memory & Teaching (`memory.py`, `teacher.py`, `persistence.py`,
  `errors.py`).
- **Chess domain** — implemented under `domains/chess/`:
  FEN reader, piece objects, legal move generation (castling, en passant,
  promotion), king-safety legality, hard/soft constraints (including material,
  check, piece safety, center control, and development), single mode
  (`normal`), `game_over` fail-safe, `DecisionTrace` output.
  **Reference implementation — demonstrates domain-neutrality, not a production chess engine.**
- **Maze domain** — implemented under `domains/maze/`:
  grid reader, wall/exit/agent objects, BFS-based shortest-path distance,
  `explore` mode, `freeze_at_position` fail-safe, plus an optional GUI
  visualizer (`domains/maze/visualiser/visualize_maze.py`, requires `pygame` and `PySide6`).
  **Reference implementation — demonstrates domain-neutrality, not a production navigation system.**
- **Terrain bucket demo** — `demos/terrain_bucket_demo.py`:
  classical shape signatures (Fourier + Hu + curvature) + Unknown Bucket
  clustering + one-shot teacher rule for terrain shapes.
- **Corridor pipeline demo** — `demos/corridor_pipeline_demo.py`:
  compact fixture that runs the full five-block loop (reader → Object Book
  classification → tracker → ThoughtEngine → world update → next frame)
  with selectable presets (`baseline`, `intersection`, `blocked_lane`,
  `overtaking`, `unavoidable`). Reachable scenarios run until the ego reaches
  its destination; `unavoidable` demonstrates the controlled-stop fail-safe.
  Optional PySide6 + pygame visualiser in `demos/visualize_corridor.py` with
  a scenario selector, and integration tests in
  `tests/test_e2e_pipeline.py`. See
  [`docs/17_corridor_demo.md`](docs/17_corridor_demo.md) for the full
  walkthrough, world-building details, and how to add scenarios.
  **Teaching fixture, not a reference domain.**
- **AV corridor deductive reasoning visualiser** — `demos/visualize_av_deduction.py`:
  optional PySide6 + pygame desktop visualiser that merges the corridor
  intersection scene (road, vehicles, signals, pedestrians) with live
  deductive concept-chain evaluation (`APPROACHES ∧ BLOCKS → STOPS_AT`).
  Side-panel tabs show the Thought Engine's decision trace, candidate
  evaluations, and live Thought-Copy deductions per tick (with a versioned
  toggle to promote/demote `STOPS_AT` between `provisional` observation and
  `active` effect via `ObjectBook.promote()` / `ObjectBook.demote()`).
  Requires `pygame` and `PySide6`. **Teaching visualiser, not a reference domain.**
  With `enable_thought_deductions=True`, deductions (when the concept is
  **active**, i.e. human-promoted) are fed back into each Thought Copy;
  `provisional` deductions remain read-only observations. The visualiser
  enables thought deductions only and composes `STOPS_AT` manually.
  Auto-composition of co-occurring shared-object matches into `provisional`
  `AND` concepts is a separate opt-in (`compose_concepts_from_matches()` and
  `EngineConfig.enable_auto_composition=True`); during projection it emits
  trace-only proposals and never mutates the shared `ObjectBook`.
- **Reference profiles** — AV (`domains/av/`), tic-tac-toe (`domains/tictactoe/`): lightweight stubs with reader, objects, actions, constraints, modes, fail-safe, and `DomainProfile`. AV includes working collision avoidance, speed limit, traffic light, and comfort constraints. Minimal compared to the full showcases (`chess`, `maze`). Tic-tac-toe has a walkthrough in `docs/15_ttt_example.md`.
  **Reference implementations — demonstrate domain-neutrality, not production systems.**
- **Inductive generalisation** —
  `core/generalize.py` adds multi-example Least General Generalisation (LGG)
  with negative example refinement, structural alignment across instances, and
  compiled executable predicates for runtime matching. Runtime induction during
  agent interaction is opt-in (`EngineConfig.enable_inductive_generalisation`),
  bounded by `max_induction_layers` and `induction_budget_ms`; unruled induced
  concepts are logged as `unruled_concept` discrepancies and never acted upon.
  Demos under `demos/`: `full_inductive_demo.py`,
  `inductive_generalization_demo.py`, `simple_induction_demo.py`,
  `n_layer_deduction.py`, `multi_object_deduction.py`,
  `concept_interaction.py` (deductive shared-intersection composition),
  `runtime_induction_demo.py`, `show_deduction.py`,
  `terrain_concept_demo.py`. Deduction visualisers:
  `demos/visualize_deduction_headless.py` (terminal report + PNG frames;
  uses pygame to rasterise, no window and no PySide6),
  `demos/visualize_deduction_pygame.py` (pygame-only GUI).

**Deliberately excluded by design:** neural networks, LLMs, embeddings,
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

Corridor end-to-end pipeline demo (full five-block loop):

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/corridor_pipeline_demo.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/corridor_pipeline_demo.py --scenario overtaking
```

Scenarios: `baseline`, `intersection`, `blocked_lane`, `overtaking`,
`unavoidable`. Reachable scenarios run until the ego reaches x=80m.
Signal precedence: a red signal controlling ANYA is always a hard stop, even
if cross traffic is running its own red light; cross-traffic signals never
override the ego signal.

Corridor pipeline visualizer (optional; requires `pygame` and `PySide6`;
choose the scenario in the Scenario box or pass `--scenario`):

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/visualize_corridor.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/visualize_corridor.py --scenario intersection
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

All 245 tests pass on `master`.

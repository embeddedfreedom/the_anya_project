> Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
> This program is free software: you can redistribute it and/or modify
> it under the terms of the GNU General Public License as published by
> the Free Software Foundation, either version 3 of the License, or
> (at your option) any later version.
# Documentation — ANYA Architecture & Domain Layer

Beginner-friendly documentation of ANYA's architecture and domain layer,
assuming no prior AI or machine-learning knowledge. Every concept is
explained with plain language, worked examples, diagrams, and references to
the actual code.

![ANYA architecture diagram — the five blocks and their data flow](anya_architecture.png)

*The five blocks and their data flow.*

## How to read this documentation

| File | What it covers | Best for |
|------|----------------|----------|
| `01_introduction.md` | What ANYA is, its philosophy, and the five blocks at a glance | First read |
| `02_architecture.md` | High-level architecture, block-by-block tour, diagrams | Understanding the system |
| `03_core_reference.md` | Module-by-module API reference for `core/` | Looking up signatures and classes |
| `04_building_a_domain.md` | Step-by-step guide to writing a new domain | Implementing a domain |
| `05_chess_example.md` | Chess domain walkthrough (`domains/chess/`) | Concrete example 1 |
| `06_maze_example.md` | Maze domain walkthrough (`domains/maze/`) | Concrete example 2 |
| `07_terrain_example.md` | Terrain bucket demo walkthrough (`demos/terrain_bucket_demo.py`) | Concrete example 3 |
| `08_glossary.md` | Plain-English definitions of every term | Quick reference |
| *`inductive_generalisation`* | *Inductive generalisation demos under `demos/` (branch `inductive_generalisation`)* | *Multi-example concept learning, runtime induction* |
| `09_quick_start.md` | Your first thirty minutes: run, read output, make a change | First run |
| `10_installation.md` | Install, verify, run tests, virtual environments | Setup |
| `11_troubleshooting.md` | Symptoms, causes, and fixes for common problems | Debugging |
| `12_faq.md` | Plain-language answers to common questions | Quick answers |
| `13_performance.md` | Cost model, tuning knobs, scaling recommendations | Performance |
| `14_diagrams.md` | ASCII architecture, data flow, and decision-cycle diagrams | Visual reference |
| `17_corridor_demo.md` | Corridor pipeline walkthrough: world building, loop, scenarios, visualiser, tests | Integration example |
| `18_av_deduction_demo.md` | AV deductive reasoning visualiser walkthrough: concept chain, live Thought-Copy deductions (`enable_thought_deductions=True`), scene, UI, tick loop. | Integration example |

## Domain locations on `master`

- **Chess** (`05_chess_example.md`) documents `domains/chess/` and
  `tests/domains/test_chess.py`.
- **Maze** (`06_maze_example.md`) documents `domains/maze/`,
  `tests/domains/test_maze.py`, `tests/test_maze.py`, and `visualize_maze.py`.
- **Terrain** (`07_terrain_example.md`) documents `demos/terrain_bucket_demo.py`.
- **Inductive generalisation** (branch `inductive_generalisation`) — demos under `demos/` show multi-example concept learning, N-layer concept chaining, concept interaction, runtime induction during agent interaction, and terrain concept induction:
  - `demos/full_inductive_demo.py` — multi-example LGG with negative refinement
  - `demos/inductive_generalization_demo.py` — human-in-the-loop correction and refinement flow
  - `demos/simple_induction_demo.py` — single-instance generalisation
  - `demos/n_layer_deduction.py` — N-layer concept chains (human → deduced → deduced…)
  - `demos/multi_object_deduction.py` — multi-object role alignment and deduction
  - `demos/concept_interaction.py` — intersection concepts composed through a shared object (human and deduced base layers, positive/negative evaluation)
  - `demos/runtime_induction_demo.py` — runtime induction during Thought Engine projection, layer capping, unruled-concept logging
  - `demos/terrain_concept_demo.py` — terrain object categories via one-shot teaching and induction
- **Corridor pipeline** (`17_corridor_demo.md`) documents the scenario
  presets and world building in `demos/corridor_pipeline_demo.py`, the
  scenario-selectable `demos/visualize_corridor.py`, the AV deductive
  reasoning visualiser `demos/visualize_av_deduction.py`, and
  `tests/test_e2e_pipeline.py`.
- **AV deductive reasoning** (`18_av_deduction_demo.md`) documents the
  AV corridor deductive reasoning visualiser in
  `demos/visualize_av_deduction.py`, the concept chain evaluation via
  `core/generalize.py`, and the scene/UI architecture.
  Also available: headless terminal output (`demos/visualize_deduction_headless.py`,
  no GUI dependencies) and pygame-only visualiser
  (`demos/visualize_deduction_pygame.py`, no PySide6 required).

## Testing

Run the full test suite from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest discover -s tests -t .
```

All 245 tests pass on `deduction_world_interaction` (`219` on `inductive_generalisation`, `197` on `master`).


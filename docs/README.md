# Documentation — ANYA Architecture & Domain Layer

Beginner-friendly documentation of ANYA's architecture and domain layer,
assuming no prior AI or machine-learning knowledge. Every concept is
explained with plain language, worked examples, diagrams, and references to
the actual code.

## How to read this documentation

| File | What it covers | Best for |
|------|----------------|----------|
| `01_introduction.md` | What ANYA is, its philosophy, and the five blocks at a glance | First read |
| `02_architecture.md` | High-level architecture, block-by-block tour, diagrams | Understanding the system |
| `03_core_reference.md` | Module-by-module API reference for `core/` | Looking up signatures and classes |
| `04_building_a_domain.md` | Step-by-step guide to writing a new domain | Implementing a domain |
| `05_chess_example.md` | Chess domain walkthrough (code on this branch) | Concrete example 1 |
| `06_maze_example.md` | Maze domain walkthrough (code on the `maze` branch) | Concrete example 2 |
| `07_terrain_example.md` | Terrain bucket demo walkthrough (code on the `terrain` branch) | Concrete example 3 |
| `08_glossary.md` | Plain-English definitions of every term | Quick reference |
| `09_quick_start.md` | Your first thirty minutes: run, read output, make a change | First run |
| `10_installation.md` | Install, verify, run tests, virtual environments | Setup |
| `11_troubleshooting.md` | Symptoms, causes, and fixes for common problems | Debugging |
| `12_faq.md` | Plain-language answers to common questions | Quick answers |
| `13_performance.md` | Cost model, tuning knobs, scaling recommendations | Performance |
| `14_diagrams.md` | ASCII architecture, data flow, and decision-cycle diagrams | Visual reference |

## Branch notes

- **Chess** documentation (`05_chess_example.md`) references code that ships
  on this branch (`hardening`, `domains/chess/`).
- **Maze** documentation (`06_maze_example.md`) is self-contained. The
  runnable implementation lives on the [`maze`] branch under
  `domains/maze/`. It is **not** present on `hardening` and is not imported
  here (docs-only change).
- **Terrain** documentation (`07_terrain_example.md`) is self-contained. The
  runnable demonstration lives on the [`terrain`] branch under
  `demos/terrain_bucket_demo.py`. It is **not** present on `hardening` and is
  not imported here.

## Testing

Run the full test suite from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest discover -s tests -t .
```

All tests pass on `hardening` before this documentation change. The docs
themselves introduce no code, so no tests are added or modified.

Branch references below are local Git branches in this repository:
`git log maze`, `git log terrain`.


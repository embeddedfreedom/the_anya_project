# 01 — Introduction

Welcome to ANYA (Amodal Networked Yield Architecture). This document explains
what ANYA is, why it exists, how it works, and how to read the rest of this
documentation. It assumes **no prior knowledge of artificial intelligence,
machine learning, neural networks, chess engines, or search algorithms**. If
you can read Python and follow a flowchart, you can understand ANYA.

## What ANYA is

ANYA is a Python framework for making decisions in "domains" — concrete
problem areas such as chess, mazes, self-driving cars, job scheduling,
tic-tac-toe, Go, and terrain recognition. A domain is any setting in which an
agent must choose among possible actions to achieve a goal.

ANYA is deliberately **not** a machine-learning system. It is:

- **not** a neural network — no layers, no weights, no backpropagation
- **not** a large language model — it never reads or writes free-form prose,
  never calls an LLM, and never parses natural language
- **not** a learned system — it does not train on data, does not use gradients,
  and does not adjust internal parameters based on experience
- **not** a game-tree search engine — no minimax, no alpha-beta, no
  transposition tables, no iterative deepening

Instead, ANYA is a **classical, symbolic, deterministic, explainable decision
framework**. Every decision it makes can be traced back to an explicit rule,
a constraint, a cost, or a piece of recognized geometry. The reasoning is
spatiotemporal: it thinks about *where* things are (space) and *what would
happen next* if it took an action (time), before deciding what to do.

## The core decision loop in plain language

Here is what ANYA does, in order, every time it needs to make a decision:

1. **Perceive.** Raw input arrives — a FEN string (chess), a maze grid, camera
   contours (terrain/AV), a job table (scheduling). A reader plugin turns that
   raw input into `Object` records. Each object says what it is (`class_name`),
   what state it's in (`domain_state`), where it is (`space`), and how it
   moves (`kinematics`).

2. **Recognize.** Each object is compared against a book of known concepts
   (the Object Book). Is this object a white pawn? A wall? A mountain? The
   book returns MATCH, UNKNOWN, or DISPUTED. If nothing matches, the object
   goes into an Unknown Bucket for later teaching.

3. **Think ahead (spatiotemporal projection).** For every action the agent
   could take, ANYA makes a private scratch copy of the world (a Thought
   Copy), applies the action to the copy, projects forward (optionally
   predicting what other agents will do), and evaluates the result against
   constraints and costs. The real world is never touched during this.

4. **Choose.** Candidates are ranked: feasible ones first, then by constraint
   violation, then by cost, then by name for a deterministic tie-break. The
   best feasible candidate is selected.

5. **Explain and remember.** A DecisionTrace records exactly what was
   considered, rejected, and selected, and why. An Episode is stored in memory
   so the system can learn from it later.

6. **Act (or fail-safe).** If no feasible candidate exists in any mode, the
   domain's fail-safe hook runs (e.g. chess declares game over, maze freezes
   the agent, AV performs a controlled stop).

## Domain-physics-before-rules ordering

ANYA follows a strict ordering for describing every domain, taken from the
ANYA Foundation specification:

> **space → connectivity → goal → rules**

This means you describe a domain in this order, and never skip ahead:

1. **Space** — What is the world made of? (squares on a board, cells in a
   grid, lanes on a road, slots in a schedule)
2. **Connectivity** — How do things relate to each other? (a knight attacks
   these squares; this wall blocks that cell; job B depends on job A)
3. **Goal** — What are we trying to achieve? (checkmate the opponent, reach
   the exit, finish all jobs before their deadlines)
4. **Rules** — What may or may not be done? (don't move into walls, don't
   capture your own pieces, don't miss deadlines)

This ordering matters because it forces you to describe the *physics* of the
domain before you describe the *behavior*. You never start by writing a search
algorithm or a learned policy. You start by describing what the world is, how
its parts connect, what you want, and what is forbidden. The engine then
searches within that physics.

## The five blocks

ANYA's core is split into five numbered blocks. Every block lives under
`core/`. Each block is described in detail in `02_architecture.md` and
referenced in `03_core_reference.md`.

| Block | Name | What it does | Key modules |
|-------|------|--------------|-------------|
| 1 | **Reader** | Turns raw input into `Object` records. Perception plugins, signature extraction, object tracking. | `core/reader.py`, `core/signature.py`, `core/tracking.py` |
| 2 | **Object Book** | Recognizes objects against named concepts (symbolic match, signature match, or human-taught rule). | `core/book.py` |
| 3 | **Thought Copy** | Deep-copies the world so candidate actions can be projected without mutating reality. Also hosts the conflict resolver. | `core/copy.py`, `core/relations.py` |
| 4 | **Thought Engine** | The decision loop: admit to working memory, generate candidates, project ahead, evaluate constraints and costs, pick the best, emit a trace. | `core/engine.py`, `core/goal.py`, `core/constraint.py`, `core/mode.py`, `core/policy.py` |
| 5 | **Memory & Teaching** | Remembers episodes, clusters unknowns, learns simple classical patterns, accepts one-shot human rules, persists everything. | `core/memory.py`, `core/teacher.py`, `core/learner.py`, `core/persistence.py`, `core/errors.py` |

The full reference for each module, including exact class and function
signatures, is in `03_core_reference.md`.

## How the blocks fit together — one sentence per block

- **Block 1 (Reader):** "Here is a raw FEN string / maze grid / video contour — turn it into objects."
- **Block 2 (Object Book):** "Is this object a white king? A wall? A mountain? Match it to a known concept."
- **Block 3 (Thought Copy):** "Make a private scratch copy of the world so I can try a move without changing the real board."
- **Block 4 (Thought Engine):** "Of all the moves I could try, which one is legal, safe, and best — and why?"
- **Block 5 (Memory & Teaching):** "Remember what happened, cluster things I don't recognize, and let a human teach me a new concept in one shot."

## The single extension point: DomainProfile

Every domain plugs into ANYA through exactly one extension point: a
`DomainProfile` (defined in `core/profile.py`). The core never imports a
domain module (`domains/chess/`, `domains/av/`, etc.). All domain-specific
semantics enter through the profile's fields and hooks:

| Profile field | Meaning |
|---------------|---------|
| `name` | Domain identifier (e.g. `"chess"`, `"maze"`, `"av"`) |
| `state_schema` | Which fields of an object's `domain_state` are canonical |
| `state_space` | `"metric"`, `"grid"`, `"graph"`, `"symbolic"`, `"custom"` |
| `time_kind` | `"continuous"`, `"discrete"`, `"event"` |
| `signature_channels` | Named vector channels used for recognition |
| `action_schemas` | What actions the domain supports (e.g. `move`, `stop`) |
| `conflict_rules` | Domain-registered conflict predicates |
| `modes` | Mode table (normal, explore, cautious, ...) |
| `constraints` | Hard and soft constraints |
| `fail_safe` | Hook invoked when no candidate works |
| `configuration` | Weights, thresholds, unknown policy |

Domains also implement hooks: `generate_candidates`, `apply_candidate`,
`evaluate_candidate`, `make_book`, `make_world`, `find_at_risk`,
`fallback_modes`, `invoke_fail_safe`, `active_agent_ids`,
`predict_agent_action`, `is_terminal`, `constraint_is_hard`,
`conflict_is_hard`, `goal_deadline_exceeded`, `canonical_state`.

## What ANYA is NOT (forbidden approaches)

ANYA's design explicitly forbids a list of common AI and search techniques.
None of these appear anywhere in the codebase, and none may be added:

| Forbidden approach | Why it is excluded |
|--------------------|-------------------|
| Neural networks / deep learning | Reasoning must be auditable and rule-based |
| LLMs / free-form language parsing | No natural-language understanding; rules are structured |
| Learned embeddings or vector databases | Signatures are classical (Fourier, Hu, curvature) |
| Gradient training / backpropagation | No learning signal to propagate |
| Minimax / alpha-beta search | Decisions come from constraint evaluation, not game-tree search |
| Transposition tables | No position cache; each projection is computed fresh |
| Iterative deepening / search budgets | Fixed horizon; no iterative deepening |
| Opening books | No precomputed opening move library |
| Endgame tablebases | No precomputed endgame database |
| Self-play tuned evaluation | Evaluation is hand-written constraints and costs |
| Learned / neural policies | Policies are deterministic rules, not learned models |

All reasoning is classical, deterministic, and rule-based. If you are looking
for a chess engine that searches millions of positions with alpha-beta, ANYA
is not it. If you want a system whose every decision can be traced back to an
explicit rule, ANYA is for you.

## Domains on this branch (`hardening`)

| Domain | Status on `hardening` | Code location |
|--------|----------------------|---------------|
| Chess | Fully implemented | `domains/chess/` on this branch |
| AV (autonomous vehicle) | Reference profile / stub | `domains/av/` on this branch |
| Tic-Tac-Toe | Reference profile | `domains/tictactoe/` on this branch |
| Go | Reference profile | `domains/go/` on this branch |
| Scheduling | Sanity slice (entry point `main.py`) | `domains/scheduling/` on this branch |
| Maze | Not on this branch | `domains/maze/` on the `maze` branch (documented here, not imported) |
| Terrain bucket | Not on this branch | `demos/terrain_bucket_demo.py` on the `terrain` branch (documented here, not imported) |

Chess, maze, and terrain each get a dedicated example document:
`05_chess_example.md`, `06_maze_example.md`, `07_terrain_example.md`.

Maze and terrain docs are self-contained explanations with code snippets.
Their runnable implementations live on their own branches and are **not**
imported onto `hardening` — this is a documentation-only change.

## How to read this documentation

| File | What it covers | Best read when |
|------|----------------|----------------|
| `01_introduction.md` | What ANYA is, philosophy, five blocks, forbidden approaches | First read (you are here) |
| `02_architecture.md` | Block-by-block tour, diagrams, decision cycle, DomainProfile | Understanding the system |
| `03_core_reference.md` | Exact class/function signatures for every `core/` module | Looking up APIs |
| `04_building_a_domain.md` | Step-by-step guide to writing a new domain | Implementing a domain |
| `05_chess_example.md` | Chess walkthrough (code on `hardening`) | Concrete example 1 |
| `06_maze_example.md` | Maze walkthrough (code on `maze` branch) | Concrete example 2 |
| `07_terrain_example.md` | Terrain bucket demo walkthrough (code on `terrain` branch) | Concrete example 3 |
| `08_glossary.md` | Plain-English definitions | Quick reference |

## Testing

Run the full test suite from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest discover -s tests -t .
```

All 136 tests pass on `hardening` before this documentation change. The docs
introduce no code, so no tests are added or modified.

## Branch notes

The documentation references local Git branches:

- `hardening` — current branch; chess code lives here under `domains/chess/`
- `maze` — maze domain under `domains/maze/` (not on `hardening`)
- `terrain` — terrain bucket demo under `demos/terrain_bucket_demo.py` (not on `hardening`)

Inspect them with `git log <branch>` or `git show <branch>:<path>`.

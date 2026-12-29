> Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
> This program is free software: you can redistribute it and/or modify
> it under the terms of the GNU General Public License as published by
> the Free Software Foundation, either version 3 of the License, or
> (at your option) any later version.
# 01 — Introduction

Welcome to ANYA. This document explains
what ANYA is, why it exists, how it works, and how to read the rest of this
documentation. It assumes **no prior knowledge of artificial intelligence,
machine learning, neural networks, chess engines, or search algorithms**. If
you can read Python and follow a flowchart, you can understand ANYA.

---

## What ANYA is

ANYA is a Python framework for making decisions in "domains" — concrete
problem areas such as chess, mazes, self-driving cars, tic-tac-toe,
and terrain recognition. A domain is any setting in which an
agent must choose among possible actions to achieve a goal.

ANYA is deliberately **not** a machine-learning system. It is:

| NOT | What ANYA does instead |
|-----|----------------------|
| Neural network | Classical symbolic reasoning over explicit `Object` records |
| Large language model | Structured rule language compiled to a deterministic AST interpreter |
| Learned system | Hand-written constraints, costs, and rules — no training data |
| Game-tree search engine | Thought Copy projection + constraint evaluation, not minimax/alpha-beta |

Instead, ANYA is a **classical, symbolic, deterministic, explainable decision
framework**. Every decision it makes can be traced back to an explicit rule,
a constraint, a cost, or a piece of recognized geometry. The reasoning is
**spatiotemporal**: it thinks about *where* things are (space) and *what would
happen next* if it took an action (time), before deciding what to do.

### The name: ANYA

ANYA comes from the Sanskrit word **अन्या (anyā)**, meaning "other." It is
unconventional in the way AI usually works — both in the old symbolic
tradition and in modern machine learning:

- **Not another chess engine.** It does not use minimax, alpha-beta, transposition tables, or opening books.
- **Not another neural system.** It does not use learned embeddings, gradient training, LLMs, or self-play.
- **Not another autonomous loop.** It yields a decision and a trace, then waits — it does not run continuously.

The name is a statement: ANYA is *other* than the usual AI approaches. It is
classical, symbolic, deterministic, and explainable — decisions trace back to
explicit rules, constraints, and costs, never to opaque weights.

**ANYA does NOT self-learn.** It does not improve through experience, does
not adapt to new domains automatically, and does not learn from its mistakes.
Every improvement requires a human to manually edit domain code (constraints,
actions, reader, config) or teach a concept. It stores episodes in memory and
logs discrepancies (misclassifications, wrong predictions, rejected rules,
fail-safes) so a human can review them and retrain the system, but it never
changes its own behavior from them.

---

## The core decision loop in plain language

Here is what ANYA does, in order, every time it needs to make a decision:

1. **Perceive.** Raw input arrives — a FEN string (chess), a maze grid,
   camera contours (terrain/AV), a grid array. A reader plugin
   turns that raw input into `Object` records. Each object says what it is
   (`class_name`), what state it's in (`domain_state`), where it is (`space`),
   and how it moves (`kinematics`).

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
   for human review only — ANYA does NOT learn from it later. Discrepancies
   (misclassifications, prediction errors, fail-safes) are appended to a
   discrepancy log so a human can review them and retrain the system.

6. **Act (or fail-safe).** If no feasible candidate exists in any mode, the
   domain's fail-safe hook runs (e.g. chess declares game over, maze freezes
   the agent, AV performs a controlled stop).

---

### Concrete trace through the loop: chess opening

Consider white to move from the starting position
`rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1`:

| Step | What happens | Concrete example |
|------|-------------|------------------|
| **Perceive** | ChessReader parses FEN → 32 piece Objects | `white_pawn` on a2, `white_king` on e1, `black_king` on e8, etc. |
| **Recognize** | Object Book matches each by `class_name` | 32 MATCH results, confidence 1.0 each |
| **Think ahead** | Generate 20 legal first moves; project each on Thought Copies | e2-e4, d2-d4, Nb1-c3, Ng1-f3, ... each projected with opponent reply |
| **Choose** | Rank by (feasible, violation, cost, action_id) | `move(e2-e4)` selected (lowest cost: center control) |
| **Explain** | DecisionTrace records all 20 candidates and reasoning | Trace shows e2-e4 cost=0.120 vs d2-d4 cost=0.150 |
| **Remember** | Episode stored in MemorySystem | Stored for audit only — ANYA does not change behavior based on past episodes |

---

### Why "classical" matters

A classical system means:

- **Deterministic**: Same input always produces same output. No randomness,
  no temperature, no sampling.
- **Auditable**: Every decision can be traced to a specific constraint,
  cost, or rule. You can print the trace and see exactly why.
- **No black box**: There are no hidden layers, no learned weights, no
  embeddings that you cannot inspect. Every number in the system has a
  definable meaning.
- **Small data**: ANYA works from zero training data. It starts with an empty
  Object Book. A human must explicitly teach each concept (one example at a
  time) using `compile_rule`. ANYA does not discover concepts on its own.

---

## How ANYA differs from classical AI

ANYA is deliberately classical and symbolic, but it is not a reimplementation
of a classical planner, cognitive architecture, or control stack.

| Classical approach | Shared idea | What ANYA does differently |
|--------------------|-------------|----------------------------|
| **Classical planners** — STRIPS, PDDL, Fast Downward, POPF | Explicit state, preconditions/effects, forward projection. | No external planner or exhaustive search. A bounded candidate set is projected on copied world states, evaluated by goals and constraints, and recorded in a `DecisionTrace`. |
| **Cognitive architectures** — Soar + SVS, ACT-R/E | Working memory, activation, internal simulation. | A domain-neutral five-block showcase with explicit object state, one-shot teaching, discrepancy logging, and a pluggable `DomainProfile` contract. |
| **Expert systems / rule engines** | Explicit symbolic rules and deterministic reasoning. | Rules operate on perceived objects and projected future states, not only on a static fact base; perception, memory, and teaching are part of the same loop. |
| **Qualitative spatial & temporal reasoning** — RCC-8, Allen interval algebra | Spatial relations and temporal ordering. | Implements concrete relations and temporal state progression inside the decision loop rather than solving a standalone CSP/SMT calculus. |
| **Model-predictive control** — AV and robotics stacks | Finite-horizon rollouts with constraint rejection. | Projects symbolic object states rather than numeric trajectories; adds concept recognition, Unknown Bucket clustering, one-shot teaching, mode fallback, and fail-safe hooks. |

**Bottom line:** ANYA borrows from these traditions but is not one of them. It is
an integrated, deterministic, non-self-learning showcase of the five blocks —
not a general planner, cognitive architecture, MPC controller, AGI system, or
neuro-symbolic model.

---

## Domain-physics-before-rules ordering

ANYA follows a strict ordering for describing every domain, taken from the
ANYA Foundation specification:

> **space → connectivity → goal → rules**

This means you describe a domain in this order, and never skip ahead:

| Step | Question | Chess example | Maze example | AV example |
|------|----------|--------------|--------------|------------|
| **1. Space** | What is the world made of? | 8×8 board, squares a1-h8 | 11×11 grid of cells | Road lanes, intersections |
| **2. Connectivity** | How do things relate? | Knight attacks 8 squares; rook slides along ranks/files | Each cell connects to 4 orthogonal neighbors | Vehicles occupy lanes; traffic lights control intersections |
| **3. Goal** | What are we trying to achieve? | Checkmate the opponent's king | Reach the exit cell | Reach destination without collision |
| **4. Rules** | What may or may not be done? | Don't move into walls; don't capture own pieces; don't leave king in check | Don't move into walls; don't leave grid | Don't collide; obey speed limits; obey traffic lights |

This ordering matters because it forces you to describe the *physics* of the
domain before you describe the *behavior*. You never start by writing a search
algorithm or a learned policy. You start by describing what the world is, how
its parts connect, what you want, and what is forbidden. The engine then
searches within that physics.

**Anti-example:** Do NOT start by writing "I'll use alpha-beta search to find
the best chess move." Instead, start with "chess is played on an 8×8 grid
(space), pieces attack along geometric lines (connectivity), the goal is
checkmate (goal), and kings cannot be left in check (rules)." The engine
derives the move selection from those physics.

---

## The five blocks

ANYA's core is split into five numbered blocks. Every block lives under
`core/`. Each block is described in detail in `02_architecture.md` and
referenced in `03_core_reference.md`.

![ANYA architecture diagram — the five blocks and their data flow](anya_architecture.png)

*The five blocks and their data flow.*

| Block | Name | What it does | Key modules |
|-------|------|--------------|-------------|
| 1 | **Reader** | Turns raw input into `Object` records. Perception plugins, signature extraction, object tracking. | `core/reader.py`, `core/signature.py`, `core/tracking.py` |
| 2 | **Object Book** | Recognizes objects against named concepts (symbolic match, signature match, or human-taught rule). | `core/book.py` |
| 3 | **Thought Copy** | Deep-copies the world so candidate actions can be projected without mutating reality. Also hosts the conflict resolver. | `core/copy.py`, `core/relations.py` |
| 4 | **Thought Engine** | The decision loop: admit to working memory, generate candidates, project ahead, evaluate constraints and costs, pick the best, emit a trace. | `core/engine.py`, `core/goal.py`, `core/constraint.py`, `core/mode.py`, `core/policy.py` |
| 5 | **Memory & Teaching** | Remembers episodes, clusters unknowns, accepts one-shot human rules, proposes deterministic inductive generalisations (Block 5 extension), persists everything. | `core/memory.py`, `core/teacher.py`, `core/generalize.py`, `core/persistence.py`, `core/errors.py` |

The full reference for each module, including exact class and function
signatures, is in `03_core_reference.md`.

---

### How the blocks fit together — one sentence per block

- **Block 1 (Reader):** "Here is a raw FEN string / maze grid / video contour — turn it into objects."
- **Block 2 (Object Book):** "Is this object a white king? A wall? A mountain? Match it to a known concept."
- **Block 3 (Thought Copy):** "Make a private scratch copy of the world so I can try a move without changing the real board."
- **Block 4 (Thought Engine):** "Of all the moves I could try, which one is legal, safe, and best — and why?"
- **Block 5 (Memory & Teaching):** "Remember what happened, cluster things I don't recognize, and let a human teach me a new concept in one shot."

---

### The single extension point: DomainProfile

Every domain plugs into ANYA through exactly one extension point: a
`DomainProfile` (defined in `core/profile.py`). The core never imports a
domain module (`domains/chess/`, `domains/av/`, etc.). All domain-specific
semantics enter through the profile's fields and hooks:

| Profile field | Meaning | Example (chess) |
|---------------|---------|-----------------|
| `name` | Domain identifier | `"chess"` |
| `state_schema` | Which fields of `domain_state` are canonical | `{"fields": ["symbol", "color", "square", "has_moved"]}` |
| `state_space` | Geometry type | `"grid"` |
| `time_kind` | Time model | `"discrete"` |
| `signature_channels` | Named vector channels for recognition | `{}` (chess uses symbolic, not signatures) |
| `action_schemas` | What actions the domain supports | `move` (primitive `"move"`) |
| `conflict_rules` | Domain-registered conflict predicates | `[]` (chess uses move-generation pruning instead) |
| `modes` | Mode table | `{"normal": ...}` (single mode) |
| `constraints` | Hard and soft constraints | `c_king_safety` (hard), `c_material` (soft) |
| `fail_safe` | Hook invoked when no candidate works | `"game_over"` |
| `configuration` | Weights, thresholds, unknown policy | `{"unknown_policy": "strict", "budget_ms": 1000}` |

Domains also implement hooks:

| Hook | Purpose | Chess example |
|------|---------|---------------|
| `make_book()` | Build Object Book with domain concepts | 32 piece concepts |
| `make_world()` | Build initial `WorldState` | Parse FEN into piece objects |
| `generate_candidates(world, agent_id)` | Generate candidate actions | All legal chess moves |
| `apply_candidate(world, candidate)` | Apply candidate to Thought Copy | Update board, side to move |
| `evaluate_candidate(projected, candidate, mode)` | Evaluate constraints/costs | King safety, material balance |
| `find_at_risk(world)` | Find at-risk object | Piece under attack |
| `fallback_modes(current_mode)` | Fallback mode order | `["normal"]` (chess is single-mode) |
| `invoke_fail_safe(world)` | Invoke fail-safe hook | `game_over()` |
| `active_agent_ids(world)` | Agents acting next step | `["agent_white"]` or `["agent_black"]` |
| `predict_agent_action(world, agent_id)` | Predict opponent action | Most frequent reply from memory |
| `is_terminal(world)` | Is world terminal? | Checkmate or stalemate |
| `constraint_is_hard(constraint, mode)` | Is constraint hard? | King safety is always hard |
| `conflict_is_hard(event, mode)` | Is conflict hard? | Domain-specific |
| `goal_deadline_exceeded(goal, candidate)` | Did deadline exceed? | N/A for chess |
| `apply_context_fact(world, fact)` | Inject external context fact | Traffic light state, weather |
| `invoke_context_fact(world, fact)` | Alias for apply_context_fact | Traffic light state, weather |
| `canonical_state(state)` | Canonical state representation | Sorted dict of domain_state fields |

---

## What ANYA is NOT (forbidden approaches)

ANYA's design explicitly forbids a list of common AI and search techniques.
None of these appear anywhere in the codebase, and none may be added:

| Forbidden approach | Why it is excluded | Code-level enforcement |
|-------------------|-------------------|----------------------|
| Neural networks / deep learning | Reasoning must be auditable and rule-based | No `torch`, `tensorflow`, `jax`, or neural layer imports anywhere |
| LLMs / free-form language parsing | No natural-language understanding; rules are structured | Teacher uses `compile_rule()` with a formal grammar, not `openai` or `anthropic` |
| Learned embeddings or vector databases | Signatures are classical (Fourier, Hu, curvature) | `core/signature.py` uses pure-Python DFT, Hu moments, curvature histograms |
| Gradient training / backpropagation | No learning signal to propagate | No learning system exists; behavior changes only through human edits or teaching |
| Minimax / alpha-beta search | Decisions come from constraint evaluation, not game-tree search | No game-tree search anywhere in `core/` or `domains/` |
| Transposition tables | No position cache; each projection is computed fresh | `state_hash()` exists for change detection, not search deduplication |
| Iterative deepening / search budgets | Fixed horizon; no iterative deepening | `EngineConfig.horizon` is fixed (default 2), no iterative deepening |
| Opening books | No precomputed opening move library | All moves generated from rules, not lookup tables |
| Endgame tablebases | No precomputed endgame database | Endgame determined by constraints (king safety, stalemate) |
| Self-play tuned evaluation | Evaluation is hand-written constraints and costs | Constraints are domain-authored, not self-play tuned |
| Learned / neural policies | Policies are deterministic rules, not learned models | `predict_agent_action()` uses frequency counting, not neural nets |

All reasoning is classical, deterministic, and rule-based. If you are looking
for a chess engine that searches millions of positions with alpha-beta, ANYA
is not it. If you want a system whose every decision can be traced back to an
explicit rule, ANYA is for you.

---

## Domains on `master`

| Domain | Status on `master` | Code location | Example doc |
|--------|--------------------|---------------|-------------|
| Chess | Implemented | `domains/chess/` | `05_chess_example.md` |
| Maze | Implemented | `domains/maze/` (plus `visualize_maze.py`) | `06_maze_example.md` |
| Terrain bucket | Demo implemented | `demos/terrain_bucket_demo.py` | `07_terrain_example.md` |
| AV (autonomous vehicle) | Reference profile | `domains/av/` | (see `02_architecture.md`) |
| Tic-Tac-Toe | Reference profile | `domains/tictactoe/` | `15_ttt_example.md` |

**Important:** All domain profiles are **reference implementations** created to prove
ANYA's domain-neutrality — that the same five core blocks (Reader, Object Book,
Thought Copy, Thought Engine, Memory & Teaching) can be applied to any problem area
without editing `core/`. They are **not hardened production systems**. The core engine
is the hardened, domain-neutral component; each `domains/<name>/` is a proof-of-concept.

Chess, maze, and terrain each get a dedicated example document, and all three
implementations live directly on `master`.

---

## How to read this documentation

| File | What it covers | Best read when |
|------|----------------|----------------|
| `01_introduction.md` | What ANYA is, philosophy, five blocks, forbidden approaches | First read (you are here) |
| `02_architecture.md` | Block-by-block tour, diagrams, decision cycle, DomainProfile | Understanding the system internals |
| `03_core_reference.md` | Exact class/function signatures for every `core/` module | Looking up APIs while coding |
| `04_building_a_domain.md` | Step-by-step guide to writing a new domain | Implementing a new domain |
| `05_chess_example.md` | Chess walkthrough (`domains/chess/`) | Concrete example 1 — runnable |
| `06_maze_example.md` | Maze walkthrough (`domains/maze/`) | Concrete example 2 — runnable |
| `07_terrain_example.md` | Terrain bucket demo walkthrough (`demos/terrain_bucket_demo.py`) | Concrete example 3 — runnable |
| `08_glossary.md` | Plain-English definitions | Quick reference for any term |
| `09_quick_start.md` | Your first thirty minutes: run, read output, make a change | First run |
| `10_installation.md` | Install, verify, run tests, virtual environments | Setup |
| `11_troubleshooting.md` | Symptoms, causes, and fixes for common problems | Debugging |
| `12_faq.md` | Plain-language answers to common questions | Quick answers |
| `13_performance.md` | Cost model, tuning knobs, scaling recommendations | Performance |
| `14_diagrams.md` | ASCII architecture diagrams | Visual reference |
| `15_ttt_example.md` | Tic-tac-toe domain walkthrough (`domains/tictactoe/`) | Concrete example 4 — runnable |
| `16_anya_for_mdcs_engineers.md` | ANYA for MDCS engineers: comparisons, deployment, ownership path | Engineering cross-reference |
| `17_corridor_demo.md` | Corridor pipeline walkthrough (full five-block loop) | Integration example |
| `18_av_deduction_demo.md` | AV deductive reasoning visualiser walkthrough | Deduction example |

---

## Testing

Run the full test suite from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest discover -s tests -t .
```

All 245 tests pass on `master`.

---

## Feature notes

Everything ships on `master`:

- **Reference domains** — `chess`, `maze`, `tictactoe`, and `av` all live under
  `domains/`, alongside `demos/terrain_bucket_demo.py` and
  `domains/maze/visualiser/visualize_maze.py`. `av` is a lightweight reference
  profile with tests under `tests/domains/test_av.py`; it runs through
  `ThoughtEngine` but is minimal compared to the full showcases (`chess`,
  `maze`, `tictactoe`).
- **Inductive generalisation** — `core/generalize.py` provides multi-example
  Least General Generalisation with negative refinement, structural alignment,
  and compiled executable predicates. New fields on `Object` (`supertype`,
  `trajectory`) and `Concept` (`layer_index`, `parent_concept`,
  `concept_chain`, `layer`) support layered concepts, and
  `teach_instance()`/`deduce_from()` in `core/teacher.py` drive teaching.
  Runtime inductive generalisation during agent interaction in `core/engine.py`
  is opt-in via `EngineConfig.enable_inductive_generalisation`,
  `max_induction_layers`, and `induction_budget_ms`. Deduction depth is capped;
  induced concepts with no executable rule are logged as `unruled_concept`
  discrepancies and never acted upon. See §28 of `ANYA_FOUNDATION.md`.
- **Thought-Copy deductions & auto-composition** — bidirectional world ↔
  deduction interaction inside Thought Copies (`WorldState.deductions`,
  `DomainProfile.derive_relations()` and `apply_deduction_effect()`, opt-in via
  `EngineConfig.enable_thought_deductions`), plus automatic provisional
  concept composition (`compose_concepts_from_matches()`, opt-in via
  `EngineConfig.enable_auto_composition`; during projection proposals are
  trace-only and never mutate the shared `ObjectBook`). Live AV domain hooks
  live in `domains/av/config.py`, `constraints.py`, and `objects.py`, and
  `demos/visualize_av_deduction.py` provides a versioned `provisional` ↔
  `active` promote/demote toggle (`ObjectBook.promote()` /
  `ObjectBook.demote()`). All inductive generalisation and deduction demos live
  under `demos/`.

**Domain maturity note:** None of the domain profiles (chess, maze, AV, tic-tac-toe) are
hardened production systems. They are reference implementations demonstrating that ANYA's
core is domain-neutral. The `core/` blocks are the hardened component; each domain is a
proof-of-concept showing how the same framework applies to a different problem area.

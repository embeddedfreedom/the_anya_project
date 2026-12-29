> Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
> This program is free software: you can redistribute it and/or modify
> it under the terms of the GNU General Public License as published by
> the Free Software Foundation, either version 3 of the License, or
> (at your option) any later version.
# 12 — Frequently Asked Questions

Plain-language answers to the questions beginners ask most often about ANYA.

---

## General

### Q: What is ANYA, in one sentence?

ANYA is a domain-neutral, classical-recognition decision framework: it
perceives the world as objects, recognizes them against known concepts,
thinks about possible actions on private thought copies, picks the best one
using hard and soft constraints, and remembers what happened — all without
neural networks, LLMs, or learned weights.

### Q: Do I need to know AI or machine learning to use ANYA?

No. ANYA assumes no AI background. If you can read Python and understand
if/then rules, you can use it. All reasoning is explicit, deterministic,
and explainable.

### Q: What does "amodal" mean?

It means ANYA is not tied to one sensory modality. It works equally well
with text (FEN chess strings), grids (mazes), contours (terrain shapes),
and structured data. There is no vision, audio, or camera
dependency.

### Q: Is ANYA a chess engine?

No. Chess is one reference domain among several. ANYA's core is
domain-neutral; chess, maze, AV, tic-tac-toe are all just
`DomainProfile` extensions of the same engine.

### Q: Why no neural networks / LLMs / embeddings?

Because ANYA's design goal is explainable, deterministic, classical
reasoning. Every decision emits a `DecisionTrace` that shows exactly why an
action was chosen. Learned weights would make that impossible.

---

## The five blocks

### Q: What are the five blocks?

1. **Reader** — turns raw input into `Object` records.
2. **Object Book** — matches objects against known concepts.
3. **Thought Copy** — a private deep copy of the world for safe projection.
4. **Thought Engine** — generates candidates, projects them, evaluates
   constraints, picks the best.
5. **Memory & Teaching** — stores episodes, clusters unknowns, supports
   one-shot teaching.

See `02_architecture.md` for the full tour.

---

## Objects and concepts

### Q: What is an Object?

The universal record ANYA uses for every entity in the world. It holds an
id, class_name, domain_state, signature, space, kinematics, relations,
salience, confidence, and more. Defined in `core/object.py` (`Object`).

### Q: What is domain_state?

A dictionary on each `Object` holding domain-specific fields (symbol,
color, square, position, speed, ...). The core never interprets it — only
the domain does.

### Q: What is a Concept?

A named idea that ANYA can recognize (e.g. "white_pawn", "wall",
"mountain"). Carries name, version, status, signature templates,
properties, allowed actions, and rules. Defined in `core/book.py`
(`Concept`).

### Q: What is the Object Book?

The book of known concepts. Classifies perceived objects against concepts
(MATCH / UNKNOWN / DISPUTED). Defined in `core/book.py` (`ObjectBook`).

### Q: Why does classify() return UNKNOWN for a new object?

An empty Object Book has no concepts, so every object classifies as
UNKNOWN. This is expected: ANYA starts with no domain concepts. Teach it
via the teacher (`core/teacher.py`) or add concepts directly.

---

## The decision engine

### Q: How does the engine pick an action?

1. Admit objects to working memory (capacity 7; ego and goal-relevant
   objects pinned).
2. Generate candidate actions (cap 64; static precondition pruning).
3. Project each candidate ahead on a Thought Copy (horizon controls how
   far, default 2).
4. Evaluate hard/soft constraints on each projection.
5. Compare candidates by the lexicographic key: feasibility, violation,
   cost, action_id.
6. If no feasible candidate in the current mode, try the next mode in the
   mode graph.
7. If no mode works or the budget expires, invoke the fail-safe.
8. Emit a `DecisionTrace` and store an `Episode`.

### Q: What is a Thought Copy?

A private deep copy of the world used to project candidates without
touching reality. The real world is never mutated during thinking.

### Q: What is a hard constraint vs. a soft constraint?

- **Hard constraint**: violation makes a candidate infeasible (filtered
  out).
- **Soft constraint**: violation adds weighted cost rather than filtering.
  The candidate stays in the running but is less attractive.

Defined in `core/constraint.py` (`Constraint`, `hard=True` / `hard=False`).

### Q: What is the mode graph?

A directed graph of modes (normal, explore, cautious, emergency_stop,
recovery) and their allowed transitions. The engine walks it when the
current mode has no feasible candidate. Defined in `core/mode.py`
(`Mode`, `mode_graph`, `reachable_modes`).

### Q: What is the fail-safe?

The hook a domain invokes when no feasible candidate exists in any mode
(e.g. chess `game_over`, maze `freeze_at_position`, AV `controlled_stop`).

---

## Memory and teaching

### Q: What is an Episode?

A record of one decision cycle stored in memory: world before, world after,
actions, observations, outcome. Defined in `core/memory.py` (`Episode`).

### Q: What is the Unknown Bucket?

Clusters objects that match no known concept, so they can be taught later.
Defined in `core/memory.py` (`UnknownBucket`).

### Q: How does one-shot teaching work?

A human provides one example and a structured rule. `compile_rule()`
parses the rule into a `RuleAST`, validates it against positive and
negative examples, creates a `Concept`, and adds it to the Object Book. No
`eval`, no `exec`, no LLM. Defined in `core/teacher.py`.

### Q: Can ANYA learn on its own?

No — no autonomous learning loop runs in the engine. ANYA does not find
recurring patterns in episodes and does not promote new concepts
autonomously. Every behavior change requires you to manually edit domain code
or teach a concept.

### Q: What is inductive generalisation in ANYA?

Deterministic attribute-based deduction implemented in `core/generalize.py`.
A human teaches ONE or MORE instances (e.g. "ball hits wall → COLLISION",
"car hits barrier → COLLISION") and gives the concept a label. ANYA then:

1. Replaces specific object names with variables (`ball` → `obj_1`, `wall` → `obj_2`).
2. Promotes concrete classes to shared supertypes (`ball`, `wall` → `rigid_body`).
3. Captures spatiotemporal relations across time steps (collision_course over steps [0,1,2]).
4. With multiple positives, computes the Least General Generalisation (LGG) —
   keeps only attributes identical across ALL positives.
5. With negatives, adds `must_not` constraints to exclude them (e.g. a bouncing
   ball is not a collision).
6. Compiles the rule into an executable predicate for matching new objects.

This is **not** neural learning — no embeddings, no gradients, no backpropagation.
The human supplies the label and approves or corrects ANYA's proposed
generalisation before it becomes active.

For a live desktop demo of concept composition and chain evaluation, run
`demos/visualize_av_deduction.py` (see `docs/18_av_deduction_demo.md`).

### Q: Can ANYA learn on its own through inductive generalisation?

No autonomous learning loop exists. Inductive generalisation is normally
human-triggered: you call `teach_instance()` or `generalise_from_multiple()`
with objects and a label, and you review the proposed generalisation. The only
automatic path is the explicit opt-in runtime induction described below, which
still requires enabling it and human promotion before any concept becomes
active; ANYA never changes its behavior without human approval.

### Q: Can ANYA induce concepts during agent interaction at runtime?

Yes — but only if you opt in. Set
`EngineConfig(enable_inductive_generalisation=True)`. When enabled, the Thought
Engine attempts inductive generalisation during projection whenever two agents
interact. It is bounded by `max_induction_layers` (default 3) and
`induction_budget_ms` (default `None`). Induced concepts with no executable
rule are logged as `unruled_concept` discrepancies but never acted upon; a
human must review and promote them.

### Q: Do deduced concepts interact with the Thought Engine and auto-compose?

Yes, when opted in (branch `deduction_world_interaction`):

- Set `EngineConfig(enable_thought_deductions=True)` and pass `book=` to
  `ThoughtEngine`. Each projection step runs a bounded bidirectional loop
  inside `WorldState.deductions`: `profile.derive_relations()` refreshes
  spatiotemporal relations, `evaluate_concept_chain()` records matches, and
  **only `active` (human-promoted)** concepts invoke
  `profile.apply_deduction_effect()` to mutate the Thought Copy. `provisional`
  concepts remain read-only observations.
- Set `EngineConfig(enable_auto_composition=True)` to let
  `compose_concepts_from_matches()` propose `provisional` `AND` composed
  concepts whenever two distinct non-composed concepts match in the same step
  and share an object ID. During projection each proposal is recorded on
  `DecisionTrace["deductions"]["auto_composed"]` with a serializable
  `definition`; the shared `ObjectBook` is not mutated, and proposals are
  deduplicated and never self-promote. A human can review a proposal and
  explicitly add/promote it later.
- Binding enumeration per concept and pass is capped by
  `EngineConfig.max_deduction_bindings` (default `256`; `0` means unlimited).
  Truncation is traced with `deduction_binding_truncated` step events and the
  `bindings_truncated` decision-trace counter.

### Q: Can ANYA recognise object categories like "mountain terrain"?

Yes. Terrain objects carry shape signatures (Fourier descriptors, Hu moments,
curvature histograms from `core.signature.py`). You can teach a "mountain"
concept via one-shot `compile_rule()` from a single example, or via inductive
generalisation from multiple mountain instances plus negative examples (hill,
plain, sea). The generalised concept then matches new mountain-like objects
never seen during teaching.

See `demos/terrain_concept_demo.py` and `07_terrain_example.md`.

### Q: How does ANYA improve if it does not learn?

ANYA logs discrepancies — misclassifications, wrong predictions, rejected
teacher rules, fail-safes, and human-flagged decisions — to
`data/discrepancies.jsonl`, linked to the episode and DecisionTrace. A human
reviews the log, fixes the cause by editing domain code or teaching a concept
with `compile_rule()`, and marks the discrepancy resolved. Logging itself never
changes behavior.

---

## Domains

### Q: How do I add a new domain?

1. Create `domains/<name>/` with `objects.py`, `reader.py`, `actions.py`,
   `constraints.py`, `modes.py`, `fail_safe.py`, `config.py`,
   `__init__.py`.
2. Implement a `DomainProfile` in `config.py`.
3. Wire `__init__.py` to export `PROFILE`, `make_world`, etc.
4. Test.

See `04_building_a_domain.md` for the complete step-by-step guide.

### Q: Which domains exist?

- **chess** — implemented under `domains/chess/` (`05_chess_example.md`).
- **maze** — implemented under `domains/maze/` (`06_maze_example.md`, plus optional GUI `visualize_maze.py`).
- **terrain** — bucket demo under `demos/terrain_bucket_demo.py` (`07_terrain_example.md`).
- **AV** — autonomous vehicle reference profile (`domains/av/`). Includes working collision avoidance, speed limit, traffic light, and comfort constraints.
- **tic-tac-toe** — reference profile (`domains/tictactoe/`).

### Q: Can I run two domains at once?

Not in a single `ThoughtEngine` instance — each engine is bound to one
`DomainProfile`. Create two engines (one per domain) if you need both.

### Q: Are the domains (chess, maze, AV, tic-tac-toe) hardened production systems?

**No.** Every domain profile under `domains/<name>/` is a **reference
implementation** created to prove ANYA's domain-neutrality — that the same
five core blocks (Reader, Object Book, Thought Copy, Thought Engine, Memory
& Teaching) can be applied to any problem area without editing `core/`.

The **core engine** (`core/`) is the hardened, domain-neutral component. Each
domain is a **proof-of-concept**: chess demonstrates turn-based board games,
maze demonstrates grid navigation, AV demonstrates continuous-time physical
control, and tic-tac-toe demonstrates a simple grid game. None of them are
production-grade chess engines, navigation systems, autonomous vehicles, or
game-playing AIs.

If you want to use ANYA in production for a specific domain, you should
harden that domain's `DomainProfile` implementation (constraints, fail-safe,
edge cases, performance tuning) to your requirements.

---

## Performance and limits

### Q: How fast is ANYA?

The chess sanity test runs in under a millisecond per decision.
Projection cost scales with `horizon × candidates × steps`. See
`13_performance.md` for details.

### Q: What are the hard limits?

| Limit | Value | Where |
|-------|-------|-------|
| Working memory capacity | 7 objects | `WORKING_MEMORY_CAPACITY` |
| Candidate cap | 64 | `CANDIDATE_CAP` |
| Max projections | 1000 | `DEFAULT_MAX_PROJECTIONS` |
| Activation hops | 3 | `MAX_HOPS` |
| Max reader plugins | 256 | `MAX_PLUGINS` |
| Max error message length | 4096 | `MAX_ERROR_MESSAGE_LENGTH` |
| Max predicates per rule | 256 | `MAX_PREDICATES_PER_RULE` |
| Max rule chars | 65536 | `MAX_RULE_CHARS` |

---

## Troubleshooting

### Q: I get `ModuleNotFoundError: No module named 'core'`

Set `PYTHONPATH=.` and run from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py chess
```

See `11_troubleshooting.md` for the full list.

### Q: My classify() returns UNKNOWN for everything

The Object Book is empty — add concepts or run the teacher. See
section 11.6 in `11_troubleshooting.md`.

### Q: All candidates are FEASIBLE=False

A hard constraint is too strict, or `generate_candidates` returns nothing.
See section 11.3 in `11_troubleshooting.md`.

### Q: The fail-safe fires when I don't expect it

No feasible candidate exists in any mode. Add more actions or relax
constraints. See section 11.5 in `11_troubleshooting.md`.

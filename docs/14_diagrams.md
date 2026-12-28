> Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
> This program is free software: you can redistribute it and/or modify
> it under the terms of the GNU General Public License as published by
> the Free Software Foundation, either version 3 of the License, or
> (at your option) any later version.
# 14 — Architecture Diagrams

Architecture diagrams of ANYA's architecture, data flow, and decision cycle:
a master architecture image followed by text-based ASCII diagrams that render
in any terminal or Markdown viewer.

**Domain maturity:** The example inputs shown in these diagrams (chess FEN,
maze arrays, AV scenes, terrain contours) come from the **reference domain
profiles** under `domains/<name>/`, which are **proof-of-concept
implementations** — not hardened production systems.

---

## Master architecture diagram

![ANYA architecture diagram — the five blocks and their data flow](anya_architecture.png)

*The five blocks and their data flow. The ASCII diagrams below expand individual parts of this picture.*

---

## Diagram 1 — The five blocks at a glance

```
┌─────────────────────────────────────────────────────────────────────┐
│                         RAW WORLD INPUT                              │
│  (FEN string, maze array, terrain contour, ...) │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│  BLOCK 1 — READER  (core/reader.py, core/signature.py,              │
│                    core/tracking.py)                                 │
│                                                                     │
│  PerceptionPlugin.read(raw_input, context)                          │
│      → PerceptionResult {frame_id, timestamp, objects,              │
│                            degraded, errors}                        │
│                                                                     │
│  Each object: Object {id, class_name, domain_state, signature,     │
│                   space, kinematics, ...}                           │
└─────────────────────────────────────────────────────────────────────┘
                              │  Object records
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│  BLOCK 2 — OBJECT BOOK  (core/book.py)                              │
│                                                                     │
│  ObjectBook.classify(obj)                                           │
│      → MatchResult {status: MATCH/UNKNOWN/DISPUTED,                 │
│                      concept, confidence}                           │
│                                                                     │
│  Unknown objects → Unknown Bucket (Block 5)                         │
└─────────────────────────────────────────────────────────────────────┘
                              │  Recognized objects + UNKNOWNs
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│  BLOCK 3 — THOUGHT COPY  (core/copy.py, core/relations.py)          │
│                                                                     │
│  copy_world(world)                                                  │
│      → WorldState (private deep copy, never mutates reality)        │
│                                                                     │
│  project_kinematics(obj, dt)   → advance position by velocity       │
│  derive_relations(world)       → spatial/temporal relations         │
│  ConflictResolver              → detect conflicts between actions   │
└─────────────────────────────────────────────────────────────────────┘
                              │  Thought Copies (one per candidate)
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│  BLOCK 4 — THOUGHT ENGINE  (core/engine.py, core/constraint.py,     │
│                              core/mode.py, core/policy.py,          │
│                              core/goal.py)                          │
│                                                                     │
│  ThoughtEngine.decide(world, profile, trace_id)                     │
│      → DecisionTrace                                                │
│                                                                     │
│  1. Admit to working memory                                         │
│  2. Spread activation                                               │
│  3. Generate candidates                                             │
│  4. Project each candidate on Thought Copy                          │
│  5. Evaluate hard/soft constraints                                  │
│  6. Rank by (feasible, violation, cost, action_id)                  │
│  7. Mode graph walk if no feasible candidate                        │
│  8. Fail-safe if nothing works                                      │
└─────────────────────────────────────────────────────────────────────┘
                              │  Selected action + DecisionTrace
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│  BLOCK 5 — MEMORY & TEACHING  (core/memory.py, core/teacher.py,     │
│                                core/persistence.py)                 │
│  Block 5 extension: core/generalize.py (deterministic induction)    │
│                                                                     │
│  add_episode(episode)          → store decision                     │
│  query_memory(seeds)           → spread activation search           │
│  compile_rule(rule_text)       → one-shot human teaching            │
│  teach_instance / deduce_from  → layered human + deduced concepts   │
│  induce_from_interaction(...)  → opt-in runtime induction proposals │
│  log_discrepancy(record)       → human review / retraining log      │
│  save_book/load_book           → persist concepts                   │
└─────────────────────────────────────────────────────────────────────┘
                              │  Episode stored
                              ▼
                    ┌───────────────────┐
                    │  NEXT DECISION    │
                    │  (uses memory)    │
                    └───────────────────┘

Domain semantics enter ONLY through DomainProfile (core/profile.py).
The core never imports a domain.
```

---

## Diagram 2 — One decision cycle, step by step

```
┌─────────────┐
│  WORLD      │  current state: objects, context, goals, mode
│  STATE      │
└──────┬──────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────────┐
│ STEP 1 — Admit to working memory                                 │
│   • Score salience for each object                               │
│   • Pin ego + goal-relevant objects                              │
│   • Capacity 7, evict lowest salience                            │
│   → WorkingMemory {objects, salience, pinned}                    │
└──────────────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────────┐
│ STEP 2 — Spread activation                                       │
│   • Seeds: object concepts, agent ids, action schemas, mode      │
│   • Query associative index (top_k=10, max 3 hops, decay 0.5)    │
│   → ActivationChain {episode links, scores}                      │
└──────────────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────────┐
│ STEP 3 — Generate candidates                                     │
│   • Domain's generate_candidates(world, agent_id)                │
│   • Static precondition pruning (remove illegal moves)           │
│   • Cap at 64 candidates                                         │
│   → Candidate[] {action_id, schema, parameters, agent_id}        │
└──────────────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────────┐
│ STEP 4 — Project each candidate                                  │
│   FOR each candidate:                                            │
│     copy_world(world)          → Thought Copy                    │
│     apply_candidate(action)    → apply ego action                │
│     FOR step 2..horizon:                                       │
│       predict_agent_action(...)  → other agents act              │
│       apply_candidate(prediction)                          │
│     ConflictResolver.resolve(...)  → conflict events             │
│   → Candidate {projection[], collision_events[], confidence}     │
└──────────────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────────┐
│ STEP 5 — Evaluate constraints                                    │
│   • Hard constraints → infeasible (filtered out)                 │
│   • Soft constraints → weighted cost                             │
│   • Unknown policy → strict/cautious/permissive                  │
│   → Candidate {feasible, total_violation, cost}                  │
└──────────────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────────┐
│ STEP 6 — Rank and select                                         │
│   Sort by: (feasible first, violation asc, cost asc, action_id)  │
│   → SELECTED candidate                                           │
└──────────────────────────────────────────────────────────────────┘
       │
       ├─ feasible candidate found ───────────────────────────────┐
       │                                                          ▼
       │                                                    ┌──────────┐
       │                                                    │ APPLY    │
       │                                                    │ to real  │
       │                                                    │ world    │
       │                                                    └────┬─────┘
       │                                                         │
       │                                                         ▼
       │                                                  ┌──────────────┐
       │                                                  │ Store        │
       │                                                  │ Episode      │
       │                                                  │ Emit         │
       │                                                  │ DecisionTrace│
       │                                                  └──────────────┘
       │
       └─ no feasible candidate in any mode ──────────────────┐
                                                              ▼
                                                       ┌─────────────┐
                                                       │ FAIL-SAFE   │
                                                       │ (domain     │
                                                       │  hook)      │
                                                       └──────┬──────┘
                                                              │
                                                              ▼
                                                       ┌──────────────┐
                                                       │ Store        │
                                                       │ Episode      │
                                                       │ Emit         │
                                                       │ DecisionTrace│
                                                       └──────────────┘
```

---

## Diagram 3 — Data flow: raw input → recognized object → concept

```
RAW INPUT
   │
   ▼
┌─────────────┐
│  Reader     │── PerceptionPlugin.read()
│  (Block 1)  │   → PerceptionResult {objects: [Object, ...]}
└──────┬──────┘
       │ Object records
       ▼
┌─────────────┐
│  Object     │── ObjectBook.classify(obj)
│  Book       │   → MatchResult
│  (Block 2)  │
│             │   status=MATCH   → concept known, confidence ≥ threshold
│             │   status=UNKNOWN → no concept matches → Unknown Bucket
│             │   status=DISPUTED→ two concepts match too closely
└──────┬──────┘
       │
   ┌───┴───┐
   │       │
   ▼       ▼
MATCH   UNKNOWN/DISPUTED
   │       │
   │       ▼
   │  ┌─────────────┐
   │  │ Unknown     │── clusters similar unknown objects
   │  │ Bucket      │   (leader clustering, radius=0.2)
   │  │ (Block 5)   │
   │  └─────────────┘
   │       │
   │       ▼ teach
   │  ┌─────────────┐
   │  │ compile_rule│── human teaches one example + rule
   │  │ (teacher)   │   → Concept added to Object Book
   │  └─────────────┘
   │       │
   │       ▼
   │   MATCH (next time)
   │
   ▼
OBJECT RECOGNIZED → available for working memory & decisions
```

---

## Diagram 4 — Mode graph (example: chess)

```
┌─────────────┐
│  normal     │ ───allowed_transitions───► │  recovery  │
│  (default)  │                            │            │
└──────┬──────┘                            └──────┬─────┘
       │                                             │
       │ no feasible candidate                       │ no feasible candidate
       ▼                                             ▼
┌─────────────┐                              ┌─────────────┐
│  game_over  │◄─────────────────────────────│  fail-safe  │
│  (fail-safe)│  (chess: checkmate/stalemate)│  (hook)     │
└─────────────┘                              └─────────────┘

Key rules:
• A mode can only transition to modes in its allowed_transitions list.
• If no mode has a feasible candidate, the domain's fail-safe hook runs.
• Modes are defined in domains/<name>/modes.py (Mode, allowed_transitions, fail_safe).
```

---

## Diagram 5 — Thought Copy projection (one candidate)

```
REAL WORLD (immutable during thinking)
   │
   ▼ copy_world()
┌─────────────────────────┐
│  THOUGHT COPY           │  step 0: identical to real world
│  (deep copy)            │
│  objects, context,      │
│  goals, mode, step=0    │
└───────────┬─────────────┘
            │ apply_candidate(ego action)
            ▼
┌─────────────────────────┐
│  step 1                 │  ego action applied
│  state_hash computed    │
│  memory.query_memory()  │  consult past episodes
└───────────┬─────────────┘
            │ predict_agent_action()  (horizon steps 2..N)
            ▼
┌─────────────────────────┐
│  step 2..horizon        │  other agents predicted & applied
│  conflict detection     │  ConflictResolver.resolve()
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│  Projected result       │  final world state + constraint eval
│  → Candidate cost       │
│  → Candidate violation  │
│  → Candidate feasible   │
└─────────────────────────┘

Real world is NEVER modified. All changes happen on the Thought Copy.
```

---

## Diagram 6 — Block dependency map

```
core/object.py     ← Object record (used by everything)
      │
      ├── core/reader.py          Block 1 — perception
      │     ├── core/signature.py  signatures (shape, movement, acceleration)
      │     └── core/tracking.py   object tracks across frames
      │
      ├── core/book.py            Block 2 — Object Book, concepts
      │
      ├── core/copy.py            Block 3 — Thought Copy, conflicts
      │     └── core/relations.py  derived relations
      │
      ├── core/engine.py          Block 4 — Thought Engine
      │     ├── core/constraint.py  hard/soft constraints
      │     ├── core/mode.py        mode graph
      │     ├── core/policy.py      agent prediction
      │     └── core/goal.py        goals
      │
      └── core/memory.py          Block 5 — memory
            ├── core/teacher.py    one-shot teaching, layering
            ├── core/generalize.py induction (Block 5 extension)
            └── core/persistence.py save/load, safe mode

core/errors.py    ← error hierarchy (used by all blocks)
core/profile.py   ← DomainProfile contract (the single extension point)
```

---

## Diagram 7 — Spatiotemporal projection timeline (one candidate)

```
REAL WORLD (immutable during thinking)
   step N, timestamp T
          │
          ▼  copy_world()  (private Thought Copy)
┌──────────────────────────────────────────────────────────────────┐
│  THOUGHT COPY  step=0, timestamp=T                               │
│  identical snapshot of real world                                │
└───────────────┬──────────────────────────────────────────────────┘
                │ apply_candidate(ego action)
                ▼
┌──────────────────────────────────────────────────────────────────┐
│  STEP 1      step=1, timestamp=T+dt                              │
│  ego action applied                                              │
│  state_hash computed                                             │
│  memory.query_memory() consulted                                 │
└───────────────┬──────────────────────────────────────────────────┘
                │ predict_agent_action()  ×1 per active agent
                ▼
┌──────────────────────────────────────────────────────────────────┐
│  STEP 2      step=2, timestamp=T+2·dt                            │
│  opponent reply 1 predicted & applied                            │
│  (single-trajectory, not minimax — one expected reply)           │
└───────────────┬──────────────────────────────────────────────────┘
                ... horizon steps ...
                ▼
┌──────────────────────────────────────────────────────────────────┐
│  STEP horizon                                                      │
│  all other agents predicted & applied                              │
└───────────────┬──────────────────────────────────────────────────┘
                │ ConflictResolver.resolve()  → conflict events
                ▼
┌──────────────────────────────────────────────────────────────────┐
│  PROJECTED RESULT                                                  │
│  → Candidate {feasible, total_violation, cost, projection[]}       │
└──────────────────────────────────────────────────────────────────┘

Real world is NEVER modified. Every thought is simulated on its own
isolated WorldState timeline with explicit time_step progression.
```

---

## Diagram 8 — Decision flow: raw input to selected action

```
RAW INPUT
   (FEN / maze array / AV scene / terrain contour)
          │
          ▼
┌─────────────────────┐
│  BLOCK 1 — READER   │  perception → Object records
│  (space, kinematics │    each object carries space + kinematics
│   + domain_state)   │    alongside domain_state
└──────────┬──────────┘
           │ Object records
           ▼
┌─────────────────────┐
│  BLOCK 2 — OBJECT   │  classify against Object Book concepts
│  BOOK               │  → MATCH / UNKNOWN / DISPUTED
└──────────┬──────────┘
           │ Recognized + UNKNOWNs
           ▼
┌─────────────────────┐
│  BLOCK 3 — THOUGHT  │  for EACH candidate:
│  COPY               │    • copy_world(world)
│  (one per cand)     │    • apply ego action (step 1)
│                     │    • predict other agents (steps 2..horizon)
│                     │    • ConflictResolver
└──────────┬──────────┘
           │ Projected candidates
           ▼
┌─────────────────────┐
│  BLOCK 4 — THOUGHT  │  hard/soft constraint eval, unknown policy,
│  ENGINE             │  rank by (feasible, violation, cost, id)
│                     │  → SELECTED candidate
└──────────┬──────────┘
           │ Selected action
           ▼
    APPLY to real world  (commit only the winner)
           │
           ▼
┌─────────────────────┐
│  BLOCK 5 — MEMORY   │  store Episode, emit DecisionTrace
│  & TEACHING         │  next decision can consult this episode
└─────────────────────┘
```

---

## Diagram 9 — Working memory & salience

```
OBJECTS in world (N objects)
          │
          ▼  score salience for each
┌────────────────────────────────────────────────────────────────┐
│  salience = 0.25·proximity + 0.25·relevance                    │
│                  + 0.25·novelty + 0.25·threat                  │
│                                                                │
│  proximity  = distance of domain_state["position"] to [0,0]    │
│               (generic core; domains override salience_weights)│
│  relevance  = goal progress                                    │
│  novelty    = 1.0 if unknown / unrecognized                    │
│  threat     = metadata threat_level                            │
└─────────────────────┬──────────────────────────────────────────┘
                      │ sort desc, pin ego + goal-relevant
                      ▼
          ┌──────────────────────┐
          │ WORKING MEMORY       │  capacity 7, evict lowest salience
          │ (pinned safe)        │  ego + goals never evicted
          └──────────────────────┘
                      │
                      ▼  seeds for spread activation
```

---

## Diagram 10 — Unknown bucket & one-shot teaching flow

```
UNKNOWN OBJECT (no concept matches)
          │
          ▼  cluster similar unknowns
┌────────────────────────────────────────────────────────────────┐
│  UNKNOWN BUCKET                                                │
│  leader clustering, radius=0.2                                 │
│  → bucket of similar unknown shapes/signatures                 │
└─────────────────────┬──────────────────────────────────────────┘
                      │ human teaches ONE example + rule
                      ▼
┌────────────────────────────────────────────────────────────────┐
│  compile_rule()                                                │
│  → Concept added to Object Book                                │
│  (version 1, status=active, source=human_taught)               │
└─────────────────────┬──────────────────────────────────────────┘
                      │ next time: MATCH
                      ▼
        OBJECT RECOGNIZED → available for decisions
```

---

## Diagram 11 — Conflict resolution

```
CANDIDATE action on Thought Copy
          │
          ▼  run all registered conflict rules
┌────────────────────────────────────────────────────────────────┐
│  ConflictResolver.resolve(world, candidate, agent_id)          │
│                                                                │
│  for each rule (sorted by name):                               │
│    predicate(world, candidate, agent_id)                       │
│      → (triggered, reason, values)                             │
│    if triggered:                                               │
│      handler → severity (hard|soft), confidence_penalty        │
│      → ConflictEvent                                           │
└─────────────────────┬──────────────────────────────────────────┘
                      │
              ┌───────┴───────┐
              │               │
          hard events       soft events
              │               │
              ▼               ▼
        feasible=False    confidence_penalty +=
        (rejected)        (cost added)
              │
              ▼
        candidate rejected with exact rule + reason
```

---

## Diagram 12 — Mode graph (chess example)

```
┌─────────────┐
│  normal     │  allowed_transitions  │  recovery  │
│  (default)  │ ────────────────────► │            │
└──────┬──────┘                       └──────┬─────┘
       │ no feasible candidate                │
       ▼ no feasible candidate                ▼
┌─────────────┐                       ┌─────────────┐
│  game_over  │◄──────────────────────│  fail-safe  │
│  (fail-safe)│   (chess: checkmate/  │   (hook)    │
└─────────────┘    stalemate)         └─────────────┘

Same skeleton for every domain; each domains/<name>/modes.py defines
its own MODES, allowed_transitions, fallback_modes, and fail_safe hook.
```

---

## Diagram 13 — DecisionTrace field groups

```
DecisionTrace (emitted for every decision)
├── identity:       trace_id, timestamp, domain, snapshot_id, world_state_hash
├── mode:           mode, final_mode, mode_switches, abandoned_modes
├── goals:          goal_summary
├── memory:         working_memory, working_memory_details, activation_chain
├── candidates[]:   per-candidate feasibility, violation, cost, projection,
│                   collision_events, rejection_reason
├── selection:      selected, selection_key, reason
├── constraints:    constraints_overridden (soft constraints accepted)
├── unknown:        unknown_objects, unknown_policy_applied
├── budget:         projections, elapsed_ms, exhausted, budget_exhausted
├── fail_safe:      invoked, hook, result, message, reason
├── discrepancy_ids: ids of discrepancies raised by this decision
├── context:        context_injections, context_injection_details
├── diagnostics:    configuration_hash, weights, plugin_versions
└── extended:       candidate_generation, mode_attempts, intentions
```

---

## Diagram 14 — Visualizer render loop (maze / chess)

```
pygame.init()  +  OPENGL context  +  60 FPS clock
          │
          ▼  each frame:
┌────────────────────────────────────────────────────────────────┐
│  1. pump events (QUIT, KEYDOWN SPACE/P/ESC, mouse orbit)      │
│  2. if auto-play: step_engine() every N seconds                │
│  3. glClear                                                    │
│  4. draw 3D scene (board/maze cubes, pieces/agent)             │
│  5. draw_ui_overlay()  → HUD: step, side, move, cost, viol,   │
│                             status text, auto-play toggle      │
│  6. pygame.display.flip()                                      │
└────────────────────────────────────────────────────────────────┘

Follows the MDCS pendulum visualiser pattern
(models/pendulum_with_DC_motor/visualiser/motor_and_pendulum_animation.py):
pure pygame + PyOpenGL, no PySide6, no extra dependencies.
```

---

## Diagram 15 — Repository layout (by responsibility)

```
core/          → domain-neutral five blocks (Reader, Object Book,
                 Thought Copy, Thought Engine, Memory & Teaching)
                 + core/generalize.py (Block 5 induction extension)
domains/*/     → one self-contained folder per domain model
                 ├── __init__.py   PROFILE, make_world, exports
                 ├── config.py     DomainProfile + make_world
                 ├── actions.py    generate_candidates + apply_candidate
                 ├── constraints.py evaluate_candidate + CONSTRAINTS
                 ├── reader.py     perception → Object records
                 ├── objects.py    domain object definitions
                 ├── policy.py     predict_agent_action
                 ├── modes.py      MODES + fallback + fail-safe
                 ├── fail_safe.py  domain fail-safe hook
                 ├── run.py        standalone entry point
                 └── visualiser/   pygame + OpenGL 3D renderer (chess, maze)
demos/         → teaching demos/fixtures (terrain bucket, corridor pipeline)
tests/         → 237 tests, all passing
trace/         → DecisionTrace rendering (print_trace)
core/          → domain-neutral five blocks (Reader, Object Book,
                 Thought Copy, Thought Engine, Memory & Teaching)
                 + core/generalize.py (Block 5 induction extension)
```

---

## How to read these diagrams

- **Arrows (►)** show data flow or control flow.
- **Blocks 1–5** correspond to the sections in `02_architecture.md`.
- **`→`** means a function call returns the value on the right.
- **Domain code** (`domains/<name>/`) plugs into the core through
  `DomainProfile` hooks — the core never imports domain code.
- All diagrams are ASCII and version-controlled with the documentation.

<!--
  Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
  This program is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.
-->
# 14 — Architecture Diagrams

ASCII diagrams of ANYA's architecture, data flow, and decision cycle. All
diagrams are text-based so they render in any terminal or Markdown viewer.

---

## Diagram 1 — The five blocks at a glance

```
┌─────────────────────────────────────────────────────────────────────┐
│                         RAW WORLD INPUT                              │
│  (FEN string, maze array, terrain contour, scheduling job list, ...) │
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
│                                core/learner.py, core/persistence.py)│
│                                                                     │
│  add_episode(episode)          → store decision                     │
│  query_memory(seeds)           → spread activation search           │
│  compile_rule(rule_text)       → one-shot human teaching            │
│  learn()                       → autonomous pattern discovery       │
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
            ├── core/teacher.py    one-shot teaching
            ├── core/learner.py    autonomous learning
            └── core/persistence.py save/load, safe mode

core/errors.py    ← error hierarchy (used by all blocks)
core/profile.py   ← DomainProfile contract (the single extension point)
```

---

## How to read these diagrams

- **Arrows (►)** show data flow or control flow.
- **Blocks 1–5** correspond to the sections in `02_architecture.md`.
- **`→`** means a function call returns the value on the right.
- **Domain code** (`domains/<name>/`) plugs into the core through
  `DomainProfile` hooks — the core never imports domain code.
- All diagrams are ASCII and version-controlled with the documentation.

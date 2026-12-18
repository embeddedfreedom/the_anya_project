<!--
  Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
  This program is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.
-->
# 13 — Performance & Scaling

How ANYA's decision cycle scales, what controls cost, and how to tune it
for your domain.

**Domain maturity:** Performance figures here are measured on the reference
domain profiles (chess, maze, AV, tic-tac-toe), which are **proof-of-concept
implementations** — not hardened production systems. Performance will vary
depending on how you implement and tune your own `DomainProfile`.

---

## Cost model

A single decision cycle costs roughly:

```
cost ≈ candidates × horizon × (apply_cost + predict_cost + constraint_cost)
       + memory_queries
       + copy_cost
```

Every factor is bounded by a hard constant, so worst-case cost is
predictable:

| Factor | Default | Hard cap | Controlled by |
|--------|---------|----------|---------------|
| Working memory capacity | 7 objects | — | `WORKING_MEMORY_CAPACITY` |
| Candidate cap | 64 | — | `CANDIDATE_CAP` (EngineConfig.candidate_cap) |
| Projection horizon | 2 steps | — | `EngineConfig.horizon` |
| Max projections | 1000 | — | `EngineConfig.max_projections` |
| Activation hops | 3 | — | `MAX_HOPS` |
| Beam width | 4 | — | `EngineConfig.beam_width` |
| Think-time budget | None | — | `EngineConfig.budget_ms` |

---

## Where time goes

| Stage | What happens | Typical cost |
|-------|--------------|--------------|
| Admit to working memory | Score salience for every world object, sort, admit up to 7 | O(objects) — trivial for < 1000 objects |
| Candidate generation | Domain's `generate_candidates(world, agent_id)` + static precondition pruning | O(candidates) — domain-dependent |
| Projection | `copy_world(world)` once per candidate, then `horizon` steps of applying actions and predicting other agents | O(candidates × horizon) — the dominant cost |
| Constraint evaluation | Hard/soft constraint checks on each projected copy | O(candidates × constraints) |
| Memory queries | Spread activation through associative index, top_k=10 per step | O(candidates × horizon × top_k) |
| Fail-safe / mode switching | Walk mode graph if no feasible candidate | O(modes) — small |

**Projection dominates.** Each projection does a full `copy_world` (deep
copy) plus `horizon` steps. Reducing `horizon` from 2 to 1 roughly halves
projection cost.

---

## Tuning knobs (EngineConfig)

Create a `ThoughtEngine` with a custom `EngineConfig`:

```python
from core.engine import EngineConfig, ThoughtEngine

config = EngineConfig(
    horizon=1,              # fewer projection steps (default 2)
    candidate_cap=32,       # fewer candidates (default 64)
    max_projections=500,    # hard cap on total projections (default 1000)
    budget_ms=50.0,         # abort after 50 ms of thinking (default None)
    beam_width=2,           # narrower beam (default 4)
    working_memory_capacity=5,  # smaller working memory (default 7)
)
engine = ThoughtEngine(PROFILE, memory, config=config)
```

| Knob | When to turn it down | When to turn it up |
|------|---------------------|--------------------|
| `horizon` | Real-time control (AV braking) where 1-step lookahead is enough | Chess-like domains where 2+ steps matter |
| `candidate_cap` | Many legal actions, most are obviously bad | Few actions, need to consider all |
| `max_projections` | Tight latency budget | Plenty of CPU, want exhaustive search |
| `budget_ms` | User-facing interactive systems | Batch/offline processing |
| `beam_width` | Need faster decisions | Need more thorough exploration |

---

## Profiling a decision

The `DecisionTrace` records budget information:

```python
trace = engine.decide(world, PROFILE, trace_id="profile_me")
budget = trace.get("budget", {})
print("projections:", budget.get("projections"))
print("elapsed_ms:", budget.get("elapsed_ms"))
print("exhausted:", budget.get("exhausted"))
```

If `exhausted` is `True`, the think-time budget ran out before a feasible
candidate was found — the engine fell back to the best-so-far or the
fail-safe.

To find the slowest part, instrument your domain's `apply_candidate` and
`predict_agent_action` — those are called inside every projection step.

---

## Memory footprint

| Item | Approximate size |
|------|-----------------|
| One `Object` | ~1–2 KB |
| One `WorldState` deep copy | ~10–100 KB (depends on object count) |
| One `Episode` | ~5–50 KB |
| One `DecisionTrace` | ~5–50 KB |
| 1000 episodes | ~5–50 MB |

Working memory holds at most 7 objects. The associative index indexes every
episode but queries are bounded by `top_k=10` and `MAX_HOPS=3`.

For long-running systems, prune old episodes or limit total episode count
in `MemorySystem`.

---

## Scaling recommendations

| Scenario | Recommendation |
|----------|----------------|
| Real-time robotics (10 Hz control) | `horizon=1`, `budget_ms=50`, `candidate_cap=32` |
| Turn-based games (chess, Go) | `horizon=2`, `candidate_cap=64`, no budget |
| Continuous control (AV) | `horizon=1`, `budget_ms=50`, `candidate_cap=32` |
| Many objects (>1000) | Reduce `working_memory_capacity`, rely on salience to admit only relevant objects |
| Many candidates (>200) | Rely on static precondition pruning in `generate_candidates` to cut candidates before projection |

---

## Learning performance

ANYA's learning is classical and bounded — no neural network inference,
no gradient training, no backprop:

- **Hazard registry lookup:** O(1) dict lookup per candidate per decision.
  Adds microseconds to evaluation.
- **Autonomous batch learner:** Runs only when `min_episodes_for_learning`
  (default 100) episodes have accumulated. Mines the corpus for feature
  tuples — O(episodes × groups) per run. Runs asynchronously after the
  decision, never blocking the thinking loop.
- **Learning log:** JSONL append per learning event — best-effort, never
  blocks the engine if I/O fails.
- **Hazard registry size:** Capped at `max_hazards` (default 4096).
  Oldest entries evicted when full.

All learning overhead is optional and can be disabled by not passing
`hazard_registry` or `learning_log_path` to `ThoughtEngine`.

---

## What does NOT affect performance

- **No neural network inference** — no GPU, no matrix multiplication.
- **No LLM calls** — no network latency, no token cost.
- **No gradient training** — no backward pass, no optimizer.

ALL reasoning is classical Python: dict lookups, list iterations, and
arithmetic. Performance is predictable and bounded.

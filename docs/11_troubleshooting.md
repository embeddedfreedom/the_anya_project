> Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
> This program is free software: you can redistribute it and/or modify
> it under the terms of the GNU General Public License as published by
> the Free Software Foundation, either version 3 of the License, or
> (at your option) any later version.
# 11 — Troubleshooting & Debugging

When ANYA behaves unexpectedly, start here. Every symptom includes the most
likely cause and a step-by-step fix.

---

## How to use this document

1. Find the symptom that matches what you see.
2. Follow the **Check** steps in order.
3. Apply the **Fix** when the check confirms the cause.
4. Re-run `python3 run_domain.py chess` and the test suite to confirm.

---

## Symptom index

| # | Symptom | Section |
|---|---------|---------|
| 1 | `ModuleNotFoundError: No module named 'core'` | 11.1 |
| 2 | `ImportError` for any core module | 11.1 |
| 3 | `python3 run_domain.py chess` prints nothing or exits silently | 11.2 |
| 4 | All candidates are `FEASIBLE=False` | 11.3 |
| 5 | The engine keeps switching modes | 11.4 |
| 6 | Fail-safe is invoked when you don't expect it | 11.5 |
| 7 | `classify()` returns `UNKNOWN` for everything | 11.6 |
| 8 | `DISPUTED` instead of `MATCH` | 11.7 |
| 9 | The same input gives different traces | 11.8 |
| 10 | Test failures after editing a domain | 11.9 |
| 11 | Projection is slow / budget exhausted | 11.10 |
| 12 | `FailSafeRequired` after three degraded frames | 11.11 |
| 13 | `PersistenceError` when loading a book or world | 11.12 |
| 14 | Trace output is hard to read | 11.13 |

---

## 11.1 — `ModuleNotFoundError: No module named 'core'`

**Symptom:**

```python
ModuleNotFoundError: No module named 'core'
```

**Cause:** Python cannot find the `core/` package. `PYTHONPATH` is not set
to the repository root.

**Check:**

```bash
echo $PYTHONPATH
```

If it is empty or does not contain the repository root, that is the cause.

**Fix:**

```bash
export PYTHONPATH=/path/to/your/anya/repository
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py chess
```

Or from within the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 run_domain.py chess
```

---

## 11.2 — `python3 run_domain.py chess` prints nothing or exits silently

**Symptom:** The command runs but produces no output, or exits with code 0
and nothing printed.

**Cause:** Usually an exception is being swallowed inside a `try/except`
block in the domain's `generate_candidates` or `apply_candidate`.

**Check:**

Run with full traceback output:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -X dev run_domain.py chess
```

Or wrap the call to catch exceptions:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -c "
import traceback
from core.engine import EngineConfig, ThoughtEngine
from core.memory import MemorySystem
from domains.chess import PROFILE, make_world
try:
    engine = ThoughtEngine(PROFILE, MemorySystem(), EngineConfig(horizon=2))
    trace = engine.decide(make_world(), PROFILE, trace_id='debug')
    from trace.log import print_trace; print_trace(trace)
except Exception:
    traceback.print_exc()
"
```

**Fix:** Fix the exception in the domain's `generate_candidates`,
`apply_candidate`, or `predict_agent_action` hook. All three are called
inside `try/except` in the engine, so errors are logged but not re-raised
unless you wrap the call yourself.

---

## 11.3 — All candidates are `FEASIBLE=False`

**Symptom:** Every candidate shows `FEASIBLE=False` and none is selected.

**Common causes:**

| Cause | Check | Fix |
|-------|-------|-----|
| Hard constraint too strict | Read the trace's `constraints` list for each candidate | Relax the constraint weight or threshold in `constraints.py` |
| `generate_candidates` returns nothing | Add a print in your domain's `generate_candidates` | Ensure at least one candidate is generated per mode |
| `strict` unknown policy | Check `unknown_policy.mode` in the profile configuration | Change to `cautious` or `permissive`, or teach the unknown concept |
| Projection error | Look for `projection error` in `rejection_reason` | Fix the action application logic in `apply_candidate` |

**Debug:** Print the trace's `candidates` list and inspect
`rejection_reason` for each:

```python
for c in trace["candidates"]:
    print(c["action_id"], c["feasible"], c.get("rejection_reason"))
```

---

## 11.4 — The engine keeps switching modes

**Symptom:** The trace shows `mode_switches` or `abandoned_modes` with
several modes tried before one works.

**Cause:** The current mode has no feasible candidate, so the engine
abandons to the next mode in the mode graph (Section 8.7 of the engine).

**Check:**

```python
print("abandoned_modes:", trace.get("abandoned_modes"))
print("final_mode:", trace.get("final_mode"))
```

**Fix:**

- If mode switching is expected (e.g. normal → recovery when overloaded),
  no fix needed — it is working as designed.
- If you want to stay in one mode, ensure that mode always has at least one
  feasible candidate (relax constraints or add a `stop`/`wait` action).
- Review the mode graph in `domains/<your_domain>/modes.py` — check
  `allowed_transitions` and `fail_safe`.

---

## 11.5 — Fail-safe is invoked when you don't expect it

**Symptom:** The trace shows `fail_safe: {invoked: true}`.

**Cause:** No feasible candidate exists in any mode, so the domain's
fail-safe hook runs (e.g. `game_over` for chess, `freeze_at_position` for
maze, `controlled_stop` for AV).

**Check:**

```python
print("fail_safe:", trace.get("fail_safe"))
print("budget_exhausted:", trace.get("budget_exhausted"))
```

**Fix:**

- Verify the fail-safe is correct for the situation (e.g. checkmate in
  chess is correct; freeze in maze when surrounded is correct).
- If the fail-safe fires too early, add more candidate actions (e.g. a
  `wait` or `stop` action that is always feasible).
- Relax hard constraints so at least one candidate passes.
- Check `budget_exhausted` — if true, increase `budget_ms` or reduce
  `horizon`/`max_projections`.

---

## 11.6 — `classify()` returns `UNKNOWN` for everything

**Symptom:** `ObjectBook.classify(obj)` returns `UNKNOWN` with confidence
0.0 for every object.

**Common causes:**

| Cause | Check | Fix |
|-------|-------|-----|
| Empty Object Book | `len(book.concepts) == 0` | Add concepts via `book.add(concept)` or teacher rules |
| Signature channel mismatch | Object has no `signature` or `signature_valid` | Ensure the reader sets `signature` from `build_visual_signature` |
| All objects below threshold | Concept `min_confidence` too high | Lower `min_confidence` or `distance_threshold` in the concept |

**Check:**

```python
print("concepts:", len(book.concepts))
for name, concept in book.concepts.items():
    print(name, concept.status, concept.distance_threshold, concept.min_confidence)
```

**Fix:** Add at least one concept to the book, or run the terrain demo
(`07_terrain_example.md`) to see one-shot teaching in action.

---

## 11.7 — `DISPUTED` instead of `MATCH`

**Symptom:** `classify()` returns `DISPUTED` — two concepts matched too
closely.

**Cause:** Two concepts have signatures within the distance threshold of
the object, so the book cannot decide which one wins.

**Fix:**

- Increase the distance between concept signatures (make templates more
  distinct).
- Raise `distance_threshold` on one concept so it is more selective.
- Retire one of the conflicting concepts (`concept.retire()`).
- The `disputed` lifecycle state means the concept is tentatively usable
  but flagged for review.

---

## 11.8 — The same input gives different traces

**Symptom:** Running the same world twice produces different `trace_id`
values or different selected actions.

**Expected behavior:**

- `trace_id` is always different (it includes a timestamp) — this is
  correct, not a bug.
- The selected action should be the same for the same input, because ALL
  reasoning is deterministic (no randomness, no neural networks).

**Check:** Compare `selected`, `candidates`, and `reason` between runs,
ignoring `trace_id` and `timestamp`.

**Fix:** If the selected action differs, check for:
- Mutable default arguments in domain code (Python gotcha).
- Dict iteration order affecting candidate order (sort candidates
  deterministically — the engine sorts by `(-recognition_confidence,
  action_id)`).
- Time-dependent values in `domain_state` (e.g. `timestamp` fields).

---

## 11.9 — Test failures after editing a domain

**Symptom:** `python3 -m unittest discover -s tests -t .` shows failures
after you changed `domains/<domain>/`.

**Common causes:**

| Cause | Check | Fix |
|-------|-------|-----|
| Changed constraint weights | Test asserts specific costs/violations | Update test expectations to match new weights |
| Added/removed candidates | Test asserts candidate count | Update test expectations |
| Changed mode graph | Test asserts mode transitions | Update test expectations |
| Renamed action_id | Test asserts specific action IDs | Update test expectations |

**Fix:** Domain tests encode behavior. When you intentionally change
behavior, update the tests. When behavior should not change, revert the
domain change or fix the bug.

Run the full suite:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest discover -s tests -t .
```

---

## 11.10 — Projection is slow / budget exhausted

**Symptom:** `budget_exhausted: true` or `elapsed_ms` is high.

**Cause:** Too many projections (`horizon × candidates × steps`) or
expensive `apply_candidate` / `predict_agent_action` hooks.

**Check:**

```python
print("budget:", trace.get("budget"))
# budget shows projections, elapsed_ms, exhausted
```

**Fix:**

| Lever | Effect |
|-------|--------|
| Reduce `horizon` (default 2) | Fewer projection steps per candidate |
| Reduce `candidate_cap` (default 64) | Fewer candidates to project |
| Reduce `max_projections` (default 1000) | Hard cap on total projections |
| Increase `budget_ms` | More time before exhaustion |
| Simplify `apply_candidate` | Faster per-step application |

These are set in `EngineConfig` when constructing `ThoughtEngine`.

---

## 11.11 — `FailSafeRequired` after three degraded frames

**Symptom:** `FailSafeRequired` exception raised by the reader registry.

**Cause:** Three consecutive degraded/failed perception frames. The reader
registry counts failures and raises this after three (Section 9.9).

**Check:**

- Is the reader input malformed (e.g. bad FEN, ragged maze rows)?
- Is the reader throwing exceptions?

**Fix:**

- Fix the reader to handle malformed input gracefully (return
  `degraded=True` with `objects=[]` rather than throwing).
- Ensure the domain's fail-safe handles `FailSafeRequired`.
- The registry disables the failing plugin for the session — restart to
  re-enable.

---

## 11.12 — `PersistenceError` when loading a book or world

**Symptom:** `PersistenceError` when calling `load_book()` or `load_world()`.

**Cause:** The file is missing, corrupt, or unreadable. Corruption
detection quarantines unreadable data.

**Check:**

```bash
ls -la <file-path>
file <file-path>
```

**Fix:**

- Restore the file from a backup.
- If the file is corrupt, delete it and re-create the book/world from
  scratch.
- `PersistenceError(critical=True)` enters safe mode — see
  `core/persistence.py` for safe-mode entry/acknowledge.

---

## 11.13 — Trace output is hard to read

**Symptom:** The `DecisionTrace` text output is dense and hard to parse.

**Fix:**

- Use the JSON form: `trace.to_dict()` gives a full dictionary.
- Use `trace.log.print_trace(trace)` (already used by `run_domain.py`) for the
  formatted text rendering.
- Filter to the fields you care about:

```python
print("selected:", trace.get("selected"))
print("reason:", trace.get("reason"))
print("final_mode:", trace.get("final_mode"))
print("budget:", trace.get("budget"))
print("fail_safe:", trace.get("fail_safe"))
```

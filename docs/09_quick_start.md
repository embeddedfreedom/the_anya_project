# 09 — Quick Start

Your first thirty minutes with ANYA. No AI background required.

This document walks you through running ANYA for the first time, reading the
output, and making your first small change. Every command is copy-pasteable
and every line of output is explained.

---

## What you need

- Python 3.11 or later
- A terminal
- About five minutes

No packages to install. ANYA uses only the Python standard library.

---

## Step 1 — Clone and run (2 minutes)

```bash
cd /home/dipto/3.Technology/AI/the_anya_project
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 main.py
```

You should see output like this:

```
==================================================================
ANYA sanity test: scheduling domain
==================================================================

Recognition (Block 1 -> Block 2):
  job_01   status=scheduled
  job_02   status=scheduled
  job_03   status=scheduled

Schedule:
  job_01   R1  t=0..3  deadline t=4  status=scheduled
  job_02   R2  t=0..2  deadline t=3  status=scheduled
  job_03   R1  t=3..6  deadline t=7  status=scheduled

==================================================================
DecisionTrace trace_scenario_1  domain=scheduling  mode=normal
==================================================================

Working memory (3 objects): job_01, job_02, job_03
Candidates in normal mode (4 evaluated):
  reassign_job_01  FEASIBLE  violation=0.000000  cost=0.120000  ← SELECTED
  ...

SELECTED: reassign_job_01  (mode=normal)
  reason: lowest cost among feasible candidates
Final mode: normal
Budget: projections=4, elapsed_ms=0.8, exhausted=False
Fail-safe: not invoked
```

`PYTHONDONTWRITEBYTECODE=1` prevents `__pycache__` creation (cleaner
repository). `PYTHONPATH=.` tells Python to import `core/` and `domains/`
from the current directory.

---

## Step 2 — What just happened (plain English)

ANYA ran the **scheduling domain** through its **five-block decision cycle**:

| Block | What it did | What you saw |
|-------|-------------|--------------|
| 1 Reader | Turned the raw scheduling input into `Object` records (jobs, resources). | The "Recognition" section listing job_01, job_02, job_03. |
| 2 Object Book | Matched each object against known concepts (e.g. "at-risk job", "job"). | Each job classified as `scheduled` with a concept match. |
| 3 Thought Copy | Made a private deep copy of the world so it could simulate changes safely. | Not visible in output — happens inside the engine. |
| 4 Thought Engine | Generated candidate actions, projected each forward, evaluated constraints, picked the best. | "Candidates in normal mode (4 evaluated)" and the `SELECTED` line. |
| 5 Memory & Teaching | Stored an episode of the decision so ANYA can remember it later. | Not visible in output — stored in memory. |

---

## Step 3 — Read the DecisionTrace

The DecisionTrace is ANYA's explainable output. Here is how to read it:

```
DecisionTrace trace_scenario_1  domain=scheduling  mode=normal
```

- **trace_scenario_1** — a unique identifier for this decision.
- **domain=scheduling** — which domain made the decision.
- **mode=normal** — the operating mode (normal / recovery / emergency_stop).

```
Working memory (3 objects): job_01, job_02, job_03
```

- Objects admitted to working memory (capacity 7). Ego and goal-relevant
  objects are pinned.

```
Candidates in normal mode (4 evaluated):
  reassign_job_01  FEASIBLE  violation=0.000000  cost=0.120000  ← SELECTED
```

- Each candidate action is evaluated. `FEASIBLE` means it passed hard
  constraints. `cost` is lower = better. `← SELECTED` marks the winner.

```
SELECTED: reassign_job_01  (mode=normal)
  reason: lowest cost among feasible candidates
```

- The chosen action and why.

```
Final mode: normal
Budget: projections=4, elapsed_ms=0.8, exhausted=False
Fail-safe: not invoked
```

- `Final mode` — the mode the decision ended in.
- `projections=4` — how many Thought Copy projections were run.
- `elapsed_ms=0.8` — how long thinking took.
- `exhausted=False` — the think-time budget was not used up.
- `Fail-safe: not invoked` — no emergency fallback was needed.

---

## Step 4 — Run the full test suite

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest discover -s tests -t .
```

Success prints `Ran N tests in X.XXXs` followed by `OK`.
All 136 tests pass on `hardening`.

---

## Step 5 — Make your first small change

Edit a constraint weight in the scheduling domain to see how it changes the
decision:

1. Open `domains/scheduling/constraints.py`.
2. Find a constraint like `deadline` and change its `weight` (e.g. `0.7` →
   `1.5`).
3. Re-run:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 main.py
```

4. Compare the `cost` values and the `SELECTED` action before and after.

The engine re-evaluates every constraint with the new weight, so a heavier
deadline weight makes deadline-related candidates more expensive and may
change which action is selected.

---

## Step 6 — Where to go next

| Goal | Document |
|------|----------|
| Install on a new machine | `10_installation.md` |
| Fix an error or unexpected behavior | `11_troubleshooting.md` |
| Understand the architecture | `02_architecture.md` |
| Write your own domain | `04_building_a_domain.md` |
| Look up a class or function | `03_core_reference.md` |
| Quick definitions | `08_glossary.md` |
| Architecture diagrams | `14_diagrams.md` |
| Performance and scaling | `13_performance.md` |
| Common questions | `12_faq.md` |

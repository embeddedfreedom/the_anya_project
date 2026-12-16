# ANYA — Amodal Networked Yield Architecture

Python 3.11+ implementation of the domain-neutral classical-recognition
framework specified in [ANYA_FOUNDATION.md](ANYA_FOUNDATION.md).

## Principles

- No neural networks, LLMs, learned embeddings, or gradient training.
- Objects carry explicit `domain_state` and travel with thought.
- Every decision emits an explainable `DecisionTrace`.
- The core is domain-neutral; chess, Go, and AV are reference profiles.
- Python standard library first.

## Project layout

```text
├── core/                 # domain-neutral records and blocks
│   ├── object.py         # Object record (§16)
│   ├── profile.py        # DomainProfile contract (§4.1, §10)
│   ├── reader.py         # Block 1 plugin contract (§5.1)
│   ├── signature.py      # Block 1 signatures, extraction, hashes (§11)
│   ├── tracking.py       # Block 1 tracks, permanence, agent ids (§7.2)
│   ├── book.py           # Block 2 Object Book minima (§6)
│   ├── copy.py           # Block 3 WorldState, Thought Copy (§7.1)
│   ├── relations.py      # Block 3 derived relations (§7.3)
│   ├── engine.py         # Block 4 decision cycle slice (§8)
│   ├── goal.py           # Goal record (§13)
│   ├── constraint.py     # Constraint record (§14)
│   ├── mode.py           # Mode record (§18.3)
│   ├── errors.py         # error hierarchy (§9.9)
│   ├── policy.py         # §8.5 — not implemented yet
│   ├── memory.py         # §9.1-9.3 — not implemented yet
│   ├── learner.py        # §9.7 — not implemented yet
│   ├── teacher.py        # §9.5-9.6 — not implemented yet
│   └── persistence.py    # §9.8 — not implemented yet
├── domains/
│   ├── scheduling/       # non-physical reference profile (§18.6)
│   ├── chess/            # not implemented yet
│   ├── go/               # not implemented yet
│   └── av/               # not implemented yet
├── trace/
│   └── log.py            # DecisionTrace renderer
├── config/
│   └── settings.py       # framework defaults
├── tests/                # unit tests
└── main.py               # scheduling sanity entry point
```

Current status:

- **Phase 1 (core foundation)** is implemented: `DomainProfile` contract,
  signature channels/validation/metrics, pure-Python shape/movement/
  acceleration extraction from contours/trajectories, `state_hash` and
  `action_hash`, tracking with lost/reacquire, and derived relations.
- **Scheduling sanity slice** (reader → Object Book symbolic path → Thought
  Copy → engine → trace → commit) is implemented.
- **Not yet implemented:** full Object Book matching/versioning/persistence
  (Phase 2), Memory (Phase 3), conflict resolver (Phase 4), full Thought Engine
  and trace schema (Phase 5), chess/Go/AV profiles, teacher, and autonomous
  learning. Visual image preprocessing (grayscale/blur/Canny) belongs to the
  later visual reader profile; the core extractors accept contours and
  trajectories.

## Run

```bash
python3 main.py
```

## Test

```bash
python3 -m unittest discover -s tests -t .
```

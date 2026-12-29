> Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
> This program is free software: you can redistribute it and/or modify
> it under the terms of the GNU General Public License as published by
> the Free Software Foundation, either version 3 of the License, or
> (at your option) any later version.

# ANYA Foundation Specification

**Version:** 2.0 — gap-closure revision  
**Status:** Core five blocks and reference domains are implemented on `master`; branch `deduction_world_interaction` adds the opt-in deductive interaction extension described in §28.7.\
**Language:** Python 3.11+ (standard library first; optional NumPy/OpenCV only for classical array and image math in the AV perception layer).  
**Hard rule:** No neural networks. No LLMs. No learned embeddings. No gradient-based training. Ever.

**Purpose:** A domain-independent thinking framework. Chess, maze, tic-tac-toe, and autonomous vehicles are reference profiles; the same five core blocks support any domain that supplies a reader and a DomainProfile.

**Domain maturity:** All domain profiles (chess, maze, AV, tic-tac-toe) are **reference implementations** created to prove ANYA's domain-neutrality — they are **not hardened production systems**. The core engine (`core/`) is the hardened, domain-neutral component; each `domains/<name>/` is a proof-of-concept showing how the same five blocks apply to a different problem area.

**Revision note:** This revision closes the 45 specification gaps and 5 consistency defects identified in v1. The full ledger is in Section 26. The v1 gap-closure changes are implemented on `master`; the later deductive interaction extension is described in §28.7.

---

## 1. Scope and Non-Negotiable Constraints

### 1.1 What ANYA is

ANYA is a thinking framework, not a game engine and not a self-driving stack. It provides:

- one object model that every domain uses;
- one perception-to-object contract;
- one concept library (the Object Book);
- one scratchpad world (the Thought Copy);
- one thinking loop (the Thought Engine);
- one memory and teaching system.

A domain layer supplies only:

1. an input reader;
2. object definitions and signatures;
3. action schemas and their preconditions/effects;
4. constraint definitions;
5. mode definitions and a fail-safe hook.

The five core blocks never contain chess, maze, tic-tac-toe, or vehicle-specific logic.

### 1.2 Hard constraints

| Constraint                      | Meaning                                                                                                                                                                                                   |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **No neural networks**          | No CNN, RNN, transformer, MLP, autoencoder, or any learned network. No pretrained weights.                                                                                                                |
| **No LLMs**                     | No API calls to language models. No text generation as a reasoning step.                                                                                                                                  |
| **No learned embeddings**       | No vector spaces trained by gradient descent or contrastive objectives.                                                                                                                                   |
| **No gradient-based training**  | No backpropagation, no reinforcement-learning policy gradients.                                                                                                                                           |
| **Classical recognition only**  | Every signature channel uses declared classical transforms. The visual profile uses Fourier descriptors, moments, Hough transforms, curvature, finite differences, smoothing, and Kalman-style residuals. |
| **Objects travel with thought** | Every thought operates on explicit object records with state, location, progression, relations, and constraints.                                                                                          |
| **Spatiotemporal reasoning**    | Every decision is projected through the domain's state space and progression; a static snapshot is never enough.                                                                                          |
| **Multi-agent world**           | Many independent actors may move at once. The system does not assume a single opponent.                                                                                                                   |
| **One-shot teaching**           | One human explanation of one instance must create a reusable concept.                                                                                                                                     |
| **Unknown Bucket**              | Unrecognized objects are clustered, never discarded. One explanation generalizes to the cluster.                                                                                                          |
| **Explainable by default**      | Every decision, rejection, abandonment, and fail-safe emits a structured trace.                                                                                                                           |
| **Python**                      | The implementation language is Python for university compatibility.                                                                                                                                       |

### 1.3 Hard rule — ANYA is not traditional AI

ANYA is **not** a traditional AI system and must never be implemented as one. The following are **forbidden** in any core block, domain profile, or extension:

| Forbidden approach                           | Reason                                                                                                                                                                                                      |
| -------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Alpha-beta search / minimax**              | Brute-force game-tree search is chess-engine thinking, not ANYA thinking. The Thought Engine projects candidates onto Thought Copies and evaluates constraints; it does not exhaustively search game trees. |
| **Transposition tables**                     | Position hashing for search-node deduplication is an engine optimization, not a cognitive primitive.                                                                                                        |
| **Null-move pruning / late move reductions** | Move-ordering heuristics from chess engines are not part of ANYA's decision cycle.                                                                                                                          |
| **Opening books**                            | Precomputed move libraries are domain lookups, not recognition or reasoning.                                                                                                                                |
| **Endgame tablebases**                       | Precomputed perfect-play databases are not allowed; the system must reason from objects, constraints, and goals.                                                                                            |
| **Evaluation functions tuned by self-play**  | Grandmaster-style positional scoring learned from millions of self-play games is forbidden.                                                                                                                 |
| **Engine-style "think-time" search budgets** | Iterative deepening within a fixed node budget is a chess-engine paradigm. ANYA uses think-time budgets for traceability and safety, not for search-depth races.                                            |

ANYA thinks through **recognition → scene model → mental simulation on Thought Copies → constraint and goal evaluation → mode abandonment → fail-safe → explainable trace**. Any proposal to add search depth, pruning, tables, books, or learned evaluation is a violation of this architecture and must be rejected.

### 1.4 Out of scope for v1

These are explicitly deferred, not forgotten:

- production real-time autonomous driving;
- full 3D mesh reconstruction from images;
- multi-machine distribution;
- the audio plugin implementation (only its interface and binding record are specified here);
- natural-language conversation with the teacher (the teacher uses the structured rule language in Section 9.5).

---

## 2. The Core Idea

ANYA does not reason through opaque statistical models, learned embeddings, or neural approximations. It reasons over explicit object records. Counts and frequencies may appear only as auditable evidence attached to a specific memory or prediction; they are never an uninterpretable model.

Every thing ANYA knows about — a chess pawn, a maze wall, a tic-tac-toe mark, a circle, a car, a pedestrian, a proof step — is an **object** with properties: identity, state, location in the domain's state space, signatures, optional geometry and dynamics, relations, allowed actions, and constraints.

Every independent actor — an opponent, another driver, a pedestrian, a competing process — is also an object, with an `agent_id`, a policy model, observed history, and predicted intentions.

To think, ANYA:

1. Brings a small set of objects into **working memory**.
2. Lets one active object, action, or context fact **invoke related memories** through the Associative Index (associative chaining).
3. Copies the current multi-agent world into a **Thought Copy**.
4. **Projects candidate actions into the future** on that copy, advancing every relevant agent through the domain's state space and progression for N steps.
5. **Actively remembers** what each agent did before, what ANYA did before, and what happened.
6. Allows **external context** (date, protest, weather, personal facts) to inject new constraints or goals mid-thought.
7. Applies **weighted constraints** (avoid the ex's neighborhood, avoid the protest zone) that can override the fastest or most efficient plan.
8. Can **abandon the current plan tree** and switch to a different mode (drive → take the tube).
9. Checks every candidate for collisions, rule violations, and constraint breaches, and reports the exact reason before deciding.

If ANYA sees something it does not recognize, the object enters the **Unknown Bucket**. One human explanation of any member teaches the whole class and every future similar object. When ANYA is wrong, it logs the discrepancy so a human can review it and retrain the system.

---

## 3. Design Principles

| Principle                               | Operational meaning                                                                                                                              |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Objects first**                       | The atomic unit of knowledge is an object record, not a feature vector or a token.                                                               |
| **Explicit evidence**                   | Every prediction is a lookup over explicit records or a declared classical formula. Counts are evidence, not a hidden model.                     |
| **Multi-agent world**                   | All independent actors are tracked and projected; the ego is not the only mover.                                                                 |
| **Spatiotemporal**                      | Every object has a location/state, signatures, a progression, and a direction of change in the domain's state space.                             |
| **Copy before commit**                  | No action touches reality until it has been tested on a Thought Copy.                                                                            |
| **Associative and projected**           | One thought invokes related memories; actions are projected N steps ahead with all agents moving.                                                |
| **Context changes goals**               | External facts can inject constraints and goals and invalidate a plan mid-thought.                                                               |
| **Constraints override efficiency**     | A high-weight constraint can reject the fastest legal route.                                                                                     |
| **Plan abandonment**                    | The system can discard the current plan tree and choose a different action or mode.                                                              |
| **Explainable by default**              | Every decision, rejection, abandonment, and fail-safe emits a structured trace.                                                                  |
| **One-shot teaching**                   | A single human explanation creates a reusable concept.                                                                                           |
| **Human-in-the-loop retraining**        | Mistakes are logged as discrepancies; a human reviews them and edits domain code or teaches concepts.                                            |
| **Bounded domain, unbounded knowledge** | The world is bounded; the concept library is not.                                                                                                |
| **No black boxes**                      | If the reason for a decision cannot be printed, the system is wrong.                                                                             |
| **Modality-agnostic perception**        | Visual, audio, symbolic, numeric, structured, graph, and event readers — all through one plugin contract.                                        |
| **Classical recognition only**          | All channels use declared classical transforms and geometry; the visual profile covers shape, movement, and acceleration. Never neural networks. |
| **Deterministic by default**            | Equal inputs and equal configuration produce equal traces and equal choices.                                                                     |
| **Fail safe, never silent**             | If no feasible action exists, a domain fail-safe hook is called and the reason is traced.                                                        |
| **Derived state is recomputed**         | Relations, collisions, and salience are derived from current records; stale copies are never trusted.                                            |
| **No silent mutation of shared state**  | The Thought Engine mutates only the Thought Copy, never the real world or shared concept library; provisional deductions and auto-composition proposals stay trace-only until human-promoted. |
| **Requirements traceability**           | Every user requirement maps to a section and an exit criterion (Section 25).                                                                     |

---

## 4. Architecture Map

The foundation has **five conceptual blocks**. Support modules are owned by a block; they are not additional blocks.

![ANYA architecture diagram — the five blocks and their data flow](docs/anya_architecture.png)

*The five blocks and their data flow.*

| Block                         | Responsibility                                                          | Modules                                                                                  |
| ----------------------------- | ----------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| **Block 1 — Object Reader**   | Raw input → objects with signatures                                     | `core/reader.py`, `core/signature.py`, `core/tracking.py`                                |
| **Block 2 — Object Book**     | Named concepts, signatures, thresholds, versions                        | `core/book.py`                                                                           |
| **Block 3 — Thought Copy**    | Independent multi-agent scratchpad world                                | `core/copy.py`, `core/relations.py`                                                      |
| **Block 4 — Thought Engine**  | Working memory, chaining, projection, context, constraints, abandonment | `core/engine.py`, `core/policy.py`, `core/goal.py`, `core/constraint.py`, `core/mode.py` |
| **Block 5 — Memory, Teacher** | Episodes, associative index, agent models, bucket, teacher, persistence | `core/memory.py`, `core/teacher.py`, `core/persistence.py`                               |
| **Cross-cutting**             | Trace, errors, configuration                                            | `trace/log.py`, `core/errors.py`, `config/settings.py`                                   |

Data flow:

```
raw input
  → Block 1 (reader, signatures, tracking)
  → Block 2 (classification against concepts)
  → Block 3 (world snapshot, Thought Copy)
  → Block 4 (think, project, validate, choose)
  → Block 5 (store episode, update models)
  → trace/log.py (structured DecisionTrace)
```

The domain layer plugs into Block 1 (reader) and supplies schemas to Blocks 3–4. It never edits Blocks 1–5.

### 4.1 Domain-neutral core contract

The core knows only these concepts:

- **Object** — an entity with identity, a domain-defined location/state, optional geometry, signatures, relations, allowed actions, and constraints.
- **State space** — a domain-defined structured location. It may be physical 2D/3D coordinates, a board grid, a graph node, a maze cell, a symbolic tuple, or any other addressable position.
- **Progression** — a domain-defined ordered sequence of states. It may be continuous seconds, discrete steps, event order, or turn order. The core never assumes meters or seconds.
- **Signature channel** — a named vector with a domain-provided extractor, metric, and weight. The visual profile uses shape/movement/acceleration; other domains may use symbolic, acoustic, numeric, or graph channels.
- **Action primitive** — one of the eight canonical operations in Section 10.
- **Relation** — a core relation (`contains`, `overlaps`, `connected`, `supports`, `blocks`, `same_agent`) or a domain-registered relation.
- **Goal, Constraint, Mode, Agent, Episode, Trace** — as specified in the relevant sections.

Every domain supplies a `DomainProfile`:

```python
class DomainProfile:
    name: str
    state_schema: dict             # fields and canonicalizer for state_hash
    state_space: str               # metric | grid | graph | symbolic | ...
    time_kind: str                 # continuous | discrete | event
    signature_channels: dict       # name -> SignatureChannel
    relation_vocabulary: dict      # name -> predicate
    action_schemas: list[ActionSchema]
    conflict_rules: list[ConflictRule]
    policy_features: dict          # what AgentModel keys on
    teacher_predicates: dict       # domain-registered predicates
    modes: dict
    constraints: list[Constraint]
    constraint_precedence: list[str]   # category order for hard-constraint filtering; defaults to [physical, contextual, personal]
    fail_safe: str
    configuration: dict
```

The five blocks never contain chess, maze, tic-tac-toe, vehicle, or any other domain's logic. Chess, maze, tic-tac-toe, and AV are **reference profiles** used to prove the contracts; they are not the definition of the framework. A logistics, proof-construction, music-analysis, chemistry, or puzzle domain can be added by supplying a `DomainProfile` and a reader plugin, with no core edits.

Physical geometry is optional. A domain that has no geometry leaves `geometry` and `dynamics` empty and uses its own state fields. A domain that has no notion of force or material leaves `physical` empty. The core reasons over object records and transitions, not over a fixed physical ontology.

### 4.2 Domain physics before rules

Before ANYA applies any game rule (win condition, legal move, capture, placement), it must first ground itself in the domain's **spaciotemporal physics** — the layout of the space, how positions connect, what blocks passage, and where the goal lies. Rules are then layered on top of that grounded model, never the other way around.

The Object record carries this grounding in `space` (location/geometry) and `kinematics` (dynamics), both optional profile payloads. The core never assumes a particular ontology; each domain declares its own. Examples:

| Domain      | Space (physics)                                                          | Rules layered on top                       |
| ----------- | ------------------------------------------------------------------------ | ------------------------------------------ |
| Maze        | Walkable cells + walls; exit position; BFS topology through open cells   | Cannot enter a wall; reach the exit        |
| Chess       | 64 squares; files, ranks, diagonals; knight-jump geometry; line-of-sight | Piece movement rules; checkmate; stalemate |
| Tic-tac-toe | 3×3 grid cells; rows, columns, diagonals                                 | Placement in empty cell; three-in-a-row    |

The engine's Thought Copy projection advances every agent through this physics first, then evaluates rules and constraints on the projected state. A candidate that is rule-legal but physically impossible (moving through a wall, jumping to a non-adjacent square with no such geometry) is rejected by the physics layer before any rule is consulted.

This ordering — **space → connectivity → goal → rules** — is what lets ANYA reason about a domain it has never seen before: it reads the shape of the world before it evaluates how to play the game within it.

---

## 5. Block 1: Object Reader

### 5.1 Plugin contract

```python
class PerceptionPlugin:
    name: str
    version: str
    modalities: list[str]        # visual | auditory | symbolic | numeric | structured | graph | event | contextual | custom
    supported_domains: list[str]

    def read(self, raw_input, context) -> "PerceptionResult":
        ...

class PerceptionResult:
    frame_id: str
    timestamp: float
    objects: list[Object]
    degraded: bool
    errors: list[str]
```

Rules:

- Plugins are registered in configuration and validated at startup (name, version, modalities, callable `read`).
- The core never imports a domain plugin directly; it calls `read()` through the interface.
- A plugin exception is caught, recorded in `PerceptionResult.errors`, and the frame is marked `degraded`.
- Three consecutive degraded frames trigger the domain fail-safe path (Section 19.5).
- A plugin must not mutate the world state or the Object Book. It returns new objects only.
- The plugin version and frame id are recorded in every DecisionTrace.

### 5.2 Reader pipeline and the visual profile

Every reader follows the same contract:

1. **Acquire.** Assign `frame_id` and a timestamp or progression index.
2. **Normalize/parse.** Convert raw input into the domain's canonical representation: pixels for vision, a board array for chess/tic-tac-toe, an event log, a numeric table for telemetry.
3. **Segment/associate.** Split the representation into candidate entities (contours, cells, records) and associate them with existing tracks.
4. **Extract signatures.** Fill the domain's declared channels (Section 11).
5. **Classify.** Match against the Object Book (Section 6.3).
6. **Compute relations.** Derived relations for the new world state (Section 7.3).
7. **Emit.** `PerceptionResult` with objects, frame id, timestamp, degraded flag, errors.

The **visual profile** instantiates this contract with classical methods:

1. **Acquire frame.**
2. **Preprocess.** Grayscale, Gaussian blur, edge detection (Canny), or thresholding.
3. **Segment.** Connected components or external contours (Suzuki–Abe). Discard regions below `min_area`.
4. **Track.** Associate regions with existing tracks (Section 7.2).
5. **Extract signatures.** Shape, movement, and acceleration channels (Section 11).
6. **Classify.** Match against the Object Book (Section 6.3).
7. **Compute relations.**
8. **Emit.**

Classical methods in the visual profile:

| What               | Methods                                                                                                                                                                                                |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Shape**          | Fourier descriptors of closed contours, Hu/Zernike moment invariants, Hough transform for lines/circles, curvature scale space                                                                         |
| **Movement**       | Trajectory segmentation into line/arc/parabola primitives, curvature spectrum, `$1`-recognizer / Protractor-style path matching, dynamic time warping on resampled paths                               |
| **Acceleration**   | Finite differences of position over time, Savitzky–Golay smoothing, Kalman-filter prediction residuals, segmentation into constant-velocity / constant-acceleration / decelerating / stationary phases |
| **Category match** | Nearest prototype in signature space, rule-based fit plus residual threshold, log-linearity tests for curves (exponential vs polynomial)                                                               |

No reader, visual or otherwise, may use a neural network, a learned embedding, or an LLM.

### 5.3 Structured and symbolic readers

Structured domains do not need image processing. Chess and tic-tac-toe are the reference examples:

- The board or grid is read directly.
- Each piece, mark, or record becomes an object with a known class, position, and agent ownership.
- Signature channels that do not apply are absent (`None`); classification uses the symbolic matching path (Section 6.3) with confidence `1.0` when the reader emits an exact symbol.
- Tactical patterns (fork, pin, double attack) are predicate concepts evaluated against the domain state, not signature matches.
- Relations (`attacks`, `blocking`, `left_of`, etc.) are computed from domain rules.
- Agent ids are domain-defined; chess and tic-tac-toe use `ego` and `opponent`.

### 5.4 Context feed

Context is not a special channel outside the object model. It enters as `ContextFact` objects:

```python
class ContextFact:
    id: str
    key: str
    value: Any
    valid_from: float | None
    valid_until: float | None
    source: str
    confidence: float
```

Domain context rules turn facts into constraints or goals:

```python
class ContextRule:
    when: dict[str, Any]        # e.g. {"event": "protest", "zone": "zone_7"}
    inject: list[Constraint | Goal]
    priority: float
```

Example: `{"event": "protest", "zone": "zone_7"}` injects `avoid(zone_7)` with weight `1.0`, hard for the AV domain. Context facts travel with the Thought Copy and can invalidate a plan mid-thought (Section 8.6).

### 5.5 Audio plugin and cross-modal binding

The audio plugin is not implemented in v1, but its contract and binding record are fixed now so the core never needs to change later.

```python
class AudioObject:
    id: str
    pitch_hz: float
    spectral_centroid: float
    spectral_rolloff: float
    direction_deg: float
    onset_time: float
    duration: float
    loudness: float

class AudioBinding:
    id: str
    audio_object_id: str
    visual_object_id: str
    score: float
    basis: str          # direction | proximity | onset_sync | combined
    time_window: float
    status: str         # bound | ambiguous | unbound
```

Binding algorithm:

1. For each audio object, find visual candidates within `binding_window` (default 200 ms) and a direction cone (default 30°).
2. Score each candidate:
   `0.4 * cos(angle) + 0.3 * (1 - distance/range) + 0.3 * (1 - |t_audio - t_visual|/window)`.
3. Assign greedily by highest score; threshold `0.6`.
4. If the top two scores are within `0.1`, mark `ambiguous`; bind neither and log both.
5. A bound audio object enriches the visual object's metadata (e.g., `engine_sound`, `siren`). An unbound audio object remains a separate object.

Conflicts: if an audio object is already bound and a higher score appears, the higher score wins; the previous binding becomes `unbound`; the change is traced.

### 5.6 Unknown objects

If the best Object Book match is below `min_confidence`:

- the object's `state` becomes `UNKNOWN`;
- it still enters the world with its signatures, `domain_state`, and any available location/kinematics;
- it is added to the Unknown Bucket (Section 9.4);
- projection uses the domain's unknown policy (Section 8.11).

Unknown objects are never silently dropped. Dropping an object is a bug, not a policy.

---

## 6. Block 2: Object Book

### 6.1 Concept record

```python
class Concept:
    name: str                      # unique
    version: int
    status: str                    # active | provisional | disputed | retired
    source: str                    # human_taught | composed
    class_type: str                # object | agent | context_fact | hazard

    signature_templates: dict      # channel name -> vector or None; visual keys: shape, movement, acceleration
    signature_valid: dict          # channel name -> bool
    signature_weights: dict        # channel name -> weight, default equal
    distance_threshold: float      # default 0.3
    min_confidence: float          # default 0.5

    properties: dict               # domain-defined attributes; visual keys: size, mass, rigid, deformable, ...
    allowed_actions: list[str]     # action schema names
    human_rule: str | None
    composition: dict | None       # {"operator": ..., "bases": [...], "parameters": {...}}
    generator_spec: dict | None
    recognizer_spec: dict | None
    inherited_properties: dict
    overrides: list[str]

    version_history: list[dict]
    created_at: float
    updated_at: float
    valid_until: float | None
    validation_stats: dict         # {"precision": ..., "recall": ..., "support": ..., "last_validated": ...}

    # Inductive generalisation (Section 28)
    supertype: str | None
    subtypes: list[str]
    object_slots: int
    temporal_horizon: int
    generalized_from: list[str]
    proposed_by: str               # human | induction | composition
    layer_index: int               # 0 = human root, 1+ = deduced
    parent_concept: str | None
    concept_chain: list[str]
    layer: str                     # human | deduced | composed
```

Core-required: a `properties` dict and `allowed_actions`. No physical property is required. The visual profile uses `size`, `rigid`, `deformable`, and `breakable`; other domains define their own attributes.

### 6.2 Source semantics

| Source                             | Default status                           | Revision rule                                              | Revalidation                                  |
| ---------------------------------- | ---------------------------------------- | ---------------------------------------------------------- | --------------------------------------------- |
| `human_taught`                     | `active`                                 | Human only. Threshold locked unless the human edits it.    | None by default; human may set `valid_until`. |
| `composed`                         | Inherits the minimum status of its bases | Rebuilt when a base changes.                               | Whenever a base concept changes.              |
| `class_type = hazard` (any source) | Same lifecycle as its source             | Used as a warning or constraint, never as an object class. | Same as its source.                           |

A `provisional` concept may still be used for recognition, but its matches are marked `provisional=true` in the trace and lower the projection confidence.

### 6.3 Matching and search

```python
def match(signatures) -> MatchResult:
    candidates = []
    for concept in active_concepts():
        confidence = combined_confidence(signatures, concept)
        if confidence >= concept.min_confidence:
            candidates.append((concept, confidence))
    candidates.sort(key=lambda c: (-c[1], -specificity(c[0]), c[0].name))
    if len(candidates) >= 2 and candidates[0][1] - candidates[1][1] < 0.05:
        return MatchResult(status="DISPUTED", candidates=candidates[:2])
    if candidates:
        return MatchResult(status="MATCH", concept=candidates[0][0], confidence=candidates[0][1],
                           alternatives=candidates[1:3])
    return MatchResult(status="UNKNOWN")
```

Rules:

- `combined_confidence` is the weighted average of per-channel confidence over valid signature channels. If no channel is valid, confidence is `0.0`.
- `specificity` = number of constrained properties + number of valid signature channels + number of predicates. Higher specificity wins ties.
- If two concepts match within `0.05`, the result is `DISPUTED`. The object is marked `DISPUTED`, both candidates are traced, and the unknown policy decides whether to act.
- The v1 search is a linear scan. An optional index (by `class_type` or signature cluster) may be added later only if it produces identical results.
- Matching is deterministic: confidence, then specificity, then concept name.

Symbolic and predicate concepts use a separate matching path. A symbol-token concept (piece, stone, record, event) is matched by the exact token emitted by the reader (`pawn`, `stone`) with confidence `1.0`. A tactical or relational concept (`knight_fork`, `pin`, `ladder`) is matched by evaluating its predicate AST against the domain state; no signature distance is used. Signature matching applies only to concepts with at least one valid signature channel. This prevents symbolic concepts from falling into the `combined_confidence = 0.0` path.

### 6.4 Versioning

```python
class VersionEntry:
    version: int
    timestamp: float
    change_type: str       # create | edit | add_negative_example | retire | restore
    summary: str
    previous_snapshot: dict
    author: str            # human | system
    reason: str
```

Every edit appends an entry. The current concept is the latest version. `previous_snapshot` stores the full prior record, not a diff: records are small, and a full snapshot makes rollback and audit trivial. A human can restore any prior version; the restore itself is a new version entry.

---

## 7. Block 3: Thought Copy

### 7.1 World state and copy semantics

```python
class WorldState:
    world_id: str
    parent_world_id: str | None
    step: int
    time_step: float             # duration of one progression unit (seconds, ply, event index, ...)
    timestamp: float
    domain: str
    time_model: str              # discrete | continuous | event
    mode: str
    objects: dict[str, Object]
    agents: dict[str, AgentModel]
    context: dict[str, ContextFact]
    goals: GoalStack
    constraints: dict[str, Constraint]
    attachments: dict[str, Attachment]
```

Copy rules:

- Deep-copy `objects`, `agents`, `context`, `goals`, `constraints`, and `attachments`.
- Share immutable data by reference: Object Book concepts, mode definitions, action schemas, domain configuration.
- Assign a new `world_id` and record `parent_world_id`.
- Mutating the copy must never affect the original. This is an exit criterion.
- The copy is destroyed after the decision. The trace stores hashes and compact snapshots, not the live copy.
- A Thought Copy never writes to persistence, memory, or the real world.

### 7.2 Tracking and object permanence

```python
class Track:
    track_id: str
    object_id: str
    agent_id: str | None
    last_state: dict
    last_position: tuple | None
    last_velocity: tuple | None
    missed_frames: int
    first_seen: float
    last_seen: float
```

Association rules:

- Gate: the profile's association metric must pass. Physical profiles use normalized position distance `<= 1.0` and velocity difference `<= domain.velocity_gate`; non-physical profiles use `last_state` or a registered association function.
- Greedy nearest assignment; ties broken by `track_id`.
- Unmatched detection creates a new track with a new `object_id`. If classification is unknown, it goes to the Unknown Bucket.
- A track with `missed_frames > max_missed_frames` (default 5) becomes `LOST`. Its `memory_links` are retained. If it reappears, re-identify by signature and `domain_state` (position in physical profiles); the new object gets a new `object_id` and `previous_id` points to the old one.
- `agent_id` assignment:
  - ego is always `ego`;
  - chess and tic-tac-toe use `ego` and `opponent`;
  - AV tracks for independent actors get `agent_<counter>`;
  - the AgentModel persists by `agent_id`, so the same physical actor keeps its history across frames.
- `object_id` is stable while the track is alive.

### 7.3 Derived relations

Relations are computed by `core/relations.py` at every perception tick and every projection step. They are derived state, not stored authority, so they can never go stale.

The core provides the derivation contract; the table below is the physical profile's vocabulary. A non-physical domain registers its own relations in `relation_vocabulary`.

| Relation                           | Definition                                                                                                                       |
| ---------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `left_of(a, b)` / `right_of(a, b)` | Sign of the projection of `a.position - b.position` on `b`'s left/right axis. AV uses the ego frame; board games use board axes. |
| `ahead_of(a, b)` / `behind(a, b)`  | Sign of the projection on `b`'s forward axis.                                                                                    |
| `inside(a, b)`                     | Point-in-polygon for 2D containers; same grid cell for board games; 3D containment later.                                        |
| `blocking(a, b)`                   | The swept volume of `a` intersects `b`'s planned path within the projection horizon.                                             |
| `attacks(a, b)`                    | Domain predicate from the action schema (chess: piece movement rules).                                                           |
| `collision_course(a, b)`           | Constant-velocity extrapolation within `T_collision` predicts center distance `< r_a + r_b + margin`.                            |
| `attached_to(a, b)`                | An `Attachment` record exists between `a` and `b`.                                                                               |

A trace may snapshot relations for one step, but the snapshot is labeled as derived and is never reloaded as truth.

### 7.4 Collision and conflict resolver

The physical profile resolves collisions with geometry. Every domain registers conflict rules over its own state; the resolver contract (detect, reject or record, trace the exact rule and values) is the same. The geometry below is the physical profile's implementation.

Shapes for v1:

- bounding circle (broad phase);
- oriented bounding box (OBB) for 2D narrow phase;
- AABB/OBB for 3D narrow phase;
- polygon intersection optional.

Broad phase: center distance `< r_a + r_b`.

Narrow phase: separating-axis test (SAT) for OBB–OBB, circle–OBB, and circle–circle.

Substeps: if displacement in one step exceeds `0.5 * min(r_a, r_b)`, subdivide `Δt` until the condition is satisfied.

| Conflict                                   | Resolution                                                                                                                                                                      |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Rigid vs rigid** (physical)              | Reject the ego action. Record contact point, normal, and the two object ids.                                                                                                    |
| **Rigid vs deformable** (physical)         | If penetration `<= deformable.max_deformation`, allow and record deformation. Otherwise reject.                                                                                 |
| **Same agent, two actions** (all profiles) | Only one action per agent per time step. Priority order: `salience` descending, then `cost` ascending, then `action_id` ascending.                                              |
| **Ego vs opponent** (all profiles)         | The opponent's trajectory is generated by its policy model. A predicted conflict invalidates the ego action.                                                                    |
| **Non-ego vs non-ego** (all profiles)      | Record a `predicted_event`. Reduce projection confidence. A hazard constraint may be triggered. Do not automatically invalidate the ego action unless the ego is also involved. |
| **Attached bodies** (physical)             | Attached objects move as one rigid body. Collision is checked on the combined shape.                                                                                            |

The resolver never guesses. Every rejection carries the object ids, the measured values, and the rule that fired.

---

## 8. Block 4: Thought Engine

The Thought Engine is the core thinking model. It does not merely test one action. It holds a working set of objects, follows associative links, projects every relevant agent forward, consults memory while projecting, reacts to context, evaluates weighted constraints, and can abandon the current plan tree entirely.

Action testing is a sub-component of this block, not a separate block.

### 8.1 Working memory

- Capacity: `7 ± 2` objects (default 7, configurable).
- Candidate-action capacity: 64 per decision (configurable).
- Admission: objects are ranked by salience descending; ties broken by `object_id`.
- Pinned objects: the ego object, the active goal object, and any object marked `critical` are never evicted.
- Eviction: lowest salience first, then oldest `last_accessed`.
- Only working-memory objects are deeply simulated. Other objects are advanced by cheap extrapolation and can be promoted if they become salient.
- Every admission, eviction, and promotion is recorded in the trace.

### 8.2 Associative chaining

Activation:

1. Seed items are the working-memory objects, the current candidate actions, and any active context facts. Seeds start at activation `1.0`.
2. Activation spreads through the Associative Index (Section 9.2) with decay `0.5` per hop, maximum `3` hops.
3. At a node, activation is the maximum over incoming paths, not the sum, to prevent runaway activation.
4. Items with activation `>= 0.2` are admitted as associated items and recorded in the trace.
5. Each link records `from`, `to`, `hop`, `score`, and `link_type`.

Link types:

- object → object (co-occurrence in episodes);
- object → episode;
- agent → episode;
- action → episode;
- context → constraint;
- constraint → episode.

Examples:

- Thinking about a knight invokes the squares it attacks, the pieces on those squares, and past positions where that knight was threatened.
- Thinking about the opponent's last move invokes their past openings, preferred responses, and any logged strategy shift.
- Considering `move(pawn, e4)` invokes past episodes where e4 was played and whether they led to advantage or loss.
- Seeing `date = Saturday` and `event = protest` invokes the usual-route block and the avoid-zone constraint.
- Thinking about `Route A` invokes `passes ex's house`, which invokes the personal constraint and its weight.

The chain is explicit: thought 1 (object state) → thought 2 (candidate action) → thought 3 (projected outcome with all agents moving) → thought 4 (a new possibility suggested by the outcome or a memory). Every link is traceable.

### 8.3 Candidate generation

For each action schema available to the ego:

1. Find working-memory objects whose `actions_allowed` contains the schema name.
2. Enumerate parameter bindings within domain limits (squares, lanes, steering angles, durations).
3. Prune bindings that fail static preconditions.
4. Include `wait`, `stop`, or `no_op` if the domain allows it.
5. Cap at 64 candidates. Order by `(salience desc, heuristic_cost asc, action_id asc)`.
6. Record the number of generated, pruned, and capped candidates in the trace summary.

Generation is deterministic. There is no random sampling in v1.

### 8.4 Multi-agent future projection

```python
def project(candidate, world, horizon, beam_width=4, time_step=None, ego_id="ego"):
    beam = [Plan(root=candidate, world=copy(world))]
    step_duration = time_step if time_step is not None else world.time_step
    for step in range(1, horizon + 1):
        next_beam = []
        for plan in beam:
            if step == 1:
                apply(plan.root.action, plan.world)
            else:
                apply(plan.next_action, plan.world)
            for agent_id, agent_model in plan.world.agents.items():
                if agent_id == ego_id:
                    continue
                action, confidence = agent_model.predict(plan.world)
                apply(action, plan.world, agent_id)
                plan.record_prediction(agent_id, action, confidence)
            advance_time(plan.world, step_duration)
            events = detect_conflicts_and_constraints(plan.world)
            plan.record(step, world_hash(plan.world), events)
            if terminal(plan, events):
                next_beam.append(plan)
                continue
            for next_action in generate_candidates(plan.world, ego_id):
                child = plan.fork()
                child.next_action = next_action
                next_beam.append(child)
        beam = top_k(next_beam, beam_width, key=candidate_key)
    return best(beam, key=candidate_key)
```

Turn order:

- `simultaneous`: all agents advance every step (AV).
- `alternating`: only the side to move acts each step (chess, tic-tac-toe); the other side is projected by policy when its turn arrives.
- `event`: agents act when their triggering event occurs; order by event time, then `agent_id`.
- `custom`: the DomainProfile supplies a deterministic ordering function.

Terminal conditions:

- goal satisfied;
- domain conflict (collision in the physical profile);
- rule violation;
- hard constraint breach;
- horizon reached;
- think-time budget exhausted.

At every projected step, before evaluating events, the engine queries the Associative Index for the step's `state_hash` and each acting agent's AgentModel. The retrieved episode ids, predicted actions, and outcomes are appended to the plan's step record. This is the active-remembering step; a projection that skips it is invalid.

Projection confidence is the minimum of recognition confidence and agent-prediction confidence along the path. A plan with low projection confidence is flagged, not silently trusted.

### 8.5 Agent policy and intentions

```python
class AgentModel:
    agent_id: str
    kind: str                    # ego | opponent | other
    observations: list[dict]     # {state_hash, pattern_key, action, outcome, timestamp}
    pattern_table: dict          # pattern_key -> {action_counts, outcome_counts, last_seen}
    strategy_shifts: list[dict]  # {episode_id, from_pattern, to_pattern, timestamp}
    prediction_accuracy: dict    # {correct, total}
    exploration_until: int | None
    last_seen: float
```

Policy features are domain-defined (Section 18). A profile may key on an exact `state_hash`, a quantized feature tuple, a symbolic token, or a graph neighborhood. Reference examples: chess and tic-tac-toe use exact `state_hash`; AV uses quantized `(relative_lane, relative_speed, relative_distance, ego_last_action)`.

Prediction:

1. **Exact pattern:** if `pattern_key` has at least two observations, return the most frequent action. Confidence = `count / total`. Ties break lexicographically by action id.
2. **Near pattern:** if no exact key and the profile declares a quantized metric (AV), use the nearest key within the declared distance limit; confidence is multiplied by `0.8`. Exact/hash keys (chess/tic-tac-toe) are exact-match only.
3. **Fallback:** the DomainProfile declares one deterministic fallback per agent kind: physical profiles use constant velocity; board profiles repeat the last action or `pass`; other profiles hold state.
4. **Exploration:** if `exploration_until > step`, use the fallback and mark confidence low.
5. Record the prediction basis in the trace: `exact_pattern`, `near_pattern`, `fallback`, or `exploration`.

Update:

- After every observed action, append an observation and update `pattern_table`.
- If the prediction was wrong for two consecutive decisions, log a `strategy_shift` and set `exploration_until = step + 5`.
- `prediction_accuracy` is updated after every observation.

Intentions are derived, not stored as truth:

```python
intentions: list[dict]  # {goal_hint, predicted_action, confidence, basis}
```

`goal_hint` comes from domain inference rules (e.g., turn signal plus lane position → "turning right"; a taught chess pattern → "kingside attack"; a taught tic-tac-toe pattern → "block the fork"). If no rule applies, the list is empty. Intentions influence salience and the trace; they never override domain feasibility checks.

### 8.6 Context injection

Context facts arrive with a timestamp and validity interval. Domain `ContextRule`s map them to constraints or goals.

If a fact arrives during thought:

1. Apply it to the Thought Copy.
2. Mark every candidate that touched the affected objects or regions as `stale`.
3. Re-evaluate stale candidates within the remaining think-time budget.
4. If a previously selected plan becomes invalid and no budget remains, return the best valid candidate with `context_changed = true`. Do not execute an invalid plan.
5. If no valid candidate remains, follow the abandonment path (Section 8.7).

Context facts are objects, so they travel with the Thought Copy and appear in the trace.

### 8.7 Constraint evaluation and abandonment

A **hard** constraint with any violation makes a candidate infeasible.

A **soft** constraint contributes a weighted violation. For a candidate:

```text
raw_violation = Σ (weight_i * violation_i)
total_violation = raw_violation / Σ weight_i        # normalized to [0, 1]
```

The normalized value is used for comparison; the raw value and each term are recorded in the trace.

Abandonment rule:

- If no candidate in the current mode is feasible, or every candidate misses the active goal's success condition or deadline, or every candidate has `total_violation > abandonment_threshold` (default `0.8`), the mode is abandoned.
- The engine clears the current plan tree, keeps objects and memory, and tries alternative modes from the mode graph.
- The alternative mode with the lowest-cost feasible candidate is selected.
- If no alternative mode has a feasible candidate, the domain fail-safe hook is called (Section 19.5).
- Every abandonment records the rejected mode, the candidates, the violating constraints, and the chosen alternative.

### 8.8 Candidate comparison

Candidates are ordered by a deterministic lexicographic key:

```python
key = (
    0 if candidate.feasible else 1,
    round(candidate.total_violation, 6),
    round(candidate.cost, 6),
    candidate.action_id,
)
```

The minimum key wins. Feasibility always dominates. A lower violation always beats a lower cost. Cost only breaks ties among equally feasible, equally violating candidates.

Cost:

```text
cost = w_progress * (1 - goal_progress)
     + w_time     * (duration / horizon)
     + w_distance * (distance / max_distance)
     + w_risk     * risk
     + w_energy   * energy
```

- Every component is normalized to `[0, 1]`.
- Domain weights sum to `1.0`; the cost is therefore `[0, 1]`.
- Chess default: `cost = 1.0` per move plus an optional domain heuristic.
- The cost breakdown is recorded in the trace.

### 8.9 Salience

```text
salience = clamp(
    w1 * proximity
  + w2 * relevance_to_goal
  + w3 * novelty
  + w4 * threat_level,
  0, 1
)
```

| Component           | Definition                                                                                                                                   |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `proximity`         | `1 - min(1, distance / influence_radius)` where `influence_radius` is a domain-configured constant (e.g., 50 m for AV, 3 squares for chess). |
| `relevance_to_goal` | Domain predicate in `[0, 1]`; e.g., a piece attacks a goal-relevant square.                                                                  |
| `novelty`           | `1 - max_similarity_to_known_concepts`; `1.0` if no concept matches.                                                                         |
| `threat_level`      | Maximum predicted collision severity or attack severity in `[0, 1]`.                                                                         |

- Weights sum to `1.0`, are configured per domain, and are recorded in the trace.
- Weights may be tuned by a human or by a deterministic grid search over labeled episodes. They are never learned by gradients.
- In chess, a checking piece has high `threat_level`. In AV, a pedestrian near the ego path has high `proximity` and high `threat_level`.

### 8.10 Confidence

Confidence is not one overloaded number. Three separate values are computed and traced:

| Confidence      | Formula                                                                  | Use                                                                                               |
| --------------- | ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------- |
| **Recognition** | `1 - min(1, distance / concept.distance_threshold)`                      | Object classification. Below `0.5` → `UNKNOWN`.                                                   |
| **Feasibility** | `clamp(min_margin / limit, 0, 1)`                                        | Physical fit, stopping distance, clearance. If no margin constraint applies, `1.0` when feasible. |
| **Projection**  | `min(recognition, agent_prediction_confidence)` along the projected path | Reliability of a future plan. Below `0.4` with high risk → fail-safe or ask the human.            |

If `limit == 0`, feasibility confidence is `1.0` when the candidate is feasible and `0.0` when it is not.

The Object field is named `recognition_confidence`. The Candidate field is named `feasibility_confidence`. The Plan field is named `projection_confidence`. No field is called simply `confidence`.

### 8.11 Unknown handling in projection

```python
class UnknownPolicy:
    mode: str                    # strict | cautious | permissive
    inflation_radius: float
    max_unknown_fraction: float
    on_critical_unknown: str     # fail_safe | ask_human | stop
```

| Mode           | Behavior                                                                                                                                                                                 |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **strict**     | Any unknown object on the ego path makes the candidate infeasible. Used where the cost of guessing is unacceptable.                                                                      |
| **cautious**   | Treat the unknown as a static obstacle with `inflation_radius`. Multiply projection confidence by `(1 - unknown_fraction)`. If the unknown lies within braking distance, it is critical. |
| **permissive** | Ignore the unknown except for direct collision checks. Used only in low-risk domains.                                                                                                    |

- If `unknown_fraction > max_unknown_fraction`, the scene is too uncertain: follow `on_critical_unknown`.
- If an unknown **agent** must be projected, use the fallback motion model and mark the prediction `unknown_agent`. Do not invent a policy history.
- A critical unknown never causes a blind action. It causes a fail-safe, a stop, or a human handover, as the domain declares.

### 8.12 Think-time budget

- Each domain sets `budget_ms` (chess 1000 ms, tic-tac-toe 1000 ms, AV 50 ms by default).
- The engine checks `time.monotonic()` after each projection. If the budget is exhausted, it stops and returns the best feasible candidate found so far with `budget_exhausted = true`.
- If no feasible candidate was found, it returns `None` and the caller invokes the fail-safe hook.
- For deterministic tests, `max_projections` is an alternative stop condition. Both the wall-clock result and the projection count are traced.
- A plan older than `max_plan_age` is discarded before execution (Section 15).

### 8.13 Decision trace

Every decision emits a structured `DecisionTrace`, including no-op decisions and fail-safes:

```python
class DecisionTrace:
    trace_id: str
    timestamp: float
    domain: str
    snapshot_id: str
    world_state_hash: str
    mode: str
    goal_summary: list[str]
    working_memory: list[str]
    activation_chain: list[dict]        # {from, to, hop, score, link_type}
    candidates: list[dict]              # full candidate records (below)
    selected: str | None
    selection_key: tuple | None
    reason: str
    context_injections: list[str]
    constraints_overridden: list[str]
    mode_switches: list[dict]
    unknown_objects: list[str]
    unknown_policy_applied: str | None
    budget: dict                        # {limit_ms, elapsed_ms, projections, max_projections, exhausted, budget_exhausted}
    fail_safe: dict                     # {invoked, hook, result, message}
    discrepancy_ids: list[str]          # discrepancies raised during this decision
    weights: dict                       # salience and cost weights
    plugin_versions: dict
    # Extended traceable summaries (supplemental, not required):
    # working_memory_details, context_injection_details, abandoned_modes,
    # candidate_generation, mode_attempts, intentions, configuration_hash,
    # budget_exhausted, induction (Section 28.6).
```

Each candidate record contains:

```python
{
  "action_id": str,
  "schema": str,
  "parameters": dict,
  "agent_id": str,
  "feasible": bool,
  "rejection_reason": str | None,
  "collision_events": list[dict],
  "constraints": list[dict],          # {id, violation, weight, hard}
  "total_violation": float,
  "raw_violation": float,
  "cost": float,
  "cost_breakdown": dict,
  "recognition_confidence": float,
  "feasibility_confidence": float,
  "projection_confidence": float,
  "projection": list[dict],           # per step: {step, world_state_hash, agent_predictions, events}
  "memories_consulted": list[str],
  "unknown_objects": list[str],
}
```

The trace is stored in `traces.jsonl` and rendered as human-readable text on demand.

---

## 9. Block 5: Memory System, Teacher, and Persistence

### 9.1 Episodes

Every completed thought chain becomes an episode:

```python
class Episode:
    id: str
    schema_version: int
    timestamp: float
    domain: str
    mode: str
    world_state_before_hash: str
    world_state_after_hash: str
    object_snapshot: list[dict]          # compact objects, not full signatures
    thought_chain: list[dict]            # links, actions, projections, context injections
    agent_observations: list[dict]       # {agent_id, state_hash, action, outcome}
    self_actions: list[dict]
    context_tags: list[str]
    outcome: str                         # success | failure | abandoned | fail_safe | no_op
    rejection_reason: str | None
    concept_versions: dict               # {concept_name: version}
    decision_trace_id: str
```

Rules:

- Every decision creates an episode, including `no_op` and `fail_safe`.
- Failure episodes are stored with the same weight as successes. The outcome label records the result; it does not silently downweight failures.
- `rejection_reason` must be specific enough to explain which object, rule, value, memory, or constraint caused the failure.
- Episodes are append-only. Corrections create a new episode with `supersedes` metadata; history is never rewritten.

### 9.2 Associative Index

The index is an in-memory lookup rebuilt from episodes at startup. It is not a separate persistent file, so it cannot drift from the episode store.

Keys:

| Key                               | Example                                                                                           |
| --------------------------------- | ------------------------------------------------------------------------------------------------- |
| `concept:<name>`                  | `concept:knight`                                                                                  |
| `signature:<channel>:<quantized>` | `signature:shape:0.12:0.44:0.08:...` (each channel vector quantized to 2 decimals, joined by `:`) |
| `agent:<agent_id>`                | `agent:opponent`                                                                                  |
| `action:<schema>`                 | `action:move_piece`                                                                               |
| `context:<tag>`                   | `context:protest_zone_7`                                                                          |
| `outcome:<label>`                 | `outcome:failure`                                                                                 |
| `mode:<id>`                       | `mode:drive`                                                                                      |

Build:

1. Scan episodes in timestamp order.
2. For each episode, collect its keys.
3. Add the episode id to each key's posting list.
4. Record co-occurrence counts between keys for activation spreading.

Query:

1. Convert the query items to keys.
2. Score each episode by the weighted sum of matching keys (`concept` 1.0, `agent` 0.8, `action` 0.6, `context` 0.6, `signature` 0.5, `outcome` 0.4).
3. Spread activation through co-occurrence links with decay `0.5`, maximum 3 hops.
4. Sort by score descending, then episode timestamp descending, then episode id.
5. Return the top `K` (default 10) with the activation path recorded in the trace.

### 9.3 Agent and self models

The `AgentModel` record is defined in Section 8.5. Storage rules:

- One model per `agent_id`, persisted in `agents.json`.
- Updated after every episode: observations, pattern counts, outcome counts, prediction accuracy, strategy shifts.
- The ego has its own `AgentModel` with `kind = ego`; this is the self model.
- The self model is queried during projection exactly like an opponent model: "What did I do last time in this state, and what happened?"
- A strategy shift is logged when the observed action differs from the prediction twice consecutively. The shift entry records the old pattern, the new pattern, and the episode id.
- `prediction_accuracy` is `correct / total`; it is displayed in the trace but never used to silently override a prediction.

### 9.4 Unknown Bucket

When an object's recognition confidence falls below `min_confidence`, it enters the bucket.

Items are compared in the profile's declared comparison space: signature channels when present, otherwise a profile-declared feature vector over `domain_state`, or exact-token equality. `signature_distance` dispatches to that metric:

```python
def signature_distance(a_signature, b_signature):
    # Both are dicts: {channel_name: vector_or_None}
    shared = [k for k in a_signature if k in b_signature
              and a_signature[k] is not None and b_signature[k] is not None]
    if not shared:
        return 1.0   # no comparable channel → maximally distant
    total = 0.0
    for k in shared:
        va, vb = a_signature[k], b_signature[k]
        total += sqrt(sum((x - y) ** 2 for x, y in zip(va, vb)) / len(va))
    return total / len(shared)
```

Clustering is deterministic leader clustering:

```python
def add_to_bucket(item):
    comparison = item.signature if item.signature else item.domain_state
    distances = [signature_distance(comparison, c.mean_signature) for c in clusters]
    if distances and min(distances) <= radius:
        c = clusters[argmin(distances)]
        c.add(item)
    else:
        clusters.append(new_cluster(item))
    if len(clusters) > max_clusters:
        merge_two_closest(clusters)
    for c in clusters:
        if c.count >= 50 and c.variance > 0.1:
            split_cluster(c)
```

```python
class UnknownCluster:
    cluster_id: str
    count: int
    mean_signature: dict
    variance: float
    first_seen: float
    last_seen: float
    sample_ids: list[str]
    status: str          # collecting | ready | taught | archived
```

Parameters:

- `radius = 0.2` (configurable).
- `max_clusters = 100`.
- `ready_for_teaching = 3`.
- Split uses deterministic 2-means with initial centers at the two farthest samples.

Lifecycle:

1. `collecting`: new items arrive.
2. `ready`: at least `ready_for_teaching` (default 3) items; surfaced to the human.
3. `taught`: a boolean flag set when a human explanation creates a concept; the cluster then transitions directly to `archived`. (`taught` is not a separate status value.)
4. `archived`: retained for history, not matched.

One explanation of any member teaches the whole cluster and every future object within the concept threshold. This is the one-shot generalization requirement.

### 9.5 Teacher interface

The teacher accepts a structured rule. It does **not** call an LLM and does not parse free-form prose.

Grammar:

```text
concept NAME:
  matches BASE?
  when PREDICATE (AND PREDICATE)*
  must_not PREDICATE (AND PREDICATE)*
  properties KEY: VALUE (, KEY: VALUE)*
  actions [NAME (, NAME)*]
  threshold FLOAT?
```

Predicate registry (v1):

| Predicate                        | Meaning                                                                     |
| -------------------------------- | --------------------------------------------------------------------------- |
| `shape_similar_to(concept, tol)` | Signature distance to a named concept is within `tol`.                      |
| `has_part(concept, min_count)`   | At least `min_count` parts match `concept`.                                 |
| `relation(a, rel, b)`            | The named relation holds (`left_of`, `inside`, `attacks`, `blocking`, ...). |
| `attacks(piece_type)`            | The object attacks a piece of the given type.                               |
| `in_zone(zone_id)`               | The object is inside a named zone.                                          |
| `distance(a, b) <op> value`      | Numeric distance comparison.                                                |
| `material(value)`                | The object's material property equals `value`.                              |
| `material_of(a, value)`          | Object `a`'s material property equals `value`.                              |
| `has_colors(color_a, color_b)`   | The object contains both named colors.                                      |
| `agent_is(a, agent_id)`          | Ownership or actor identity.                                                |

Compilation pipeline:

1. Lex and parse to an AST. Syntax errors report line and column.
2. Validate predicate names, arity, and argument types.
3. Bind predicates to object fields and domain functions.
4. Compile to an AST interpreter. No `eval`, no `exec`, no dynamic imports.
5. Test the positive example. It must match; otherwise reject the rule with the failing predicate.
6. Test every negative example. None may match; otherwise reject with the matching example id.
7. Create the concept with `source = human_taught`, `version = 1`, and the given threshold (default `0.3`).
8. Store the explanation as an episode so the system remembers why the concept exists.

One-shot flow for a perceptual concept:

1. The human selects one object in the Unknown Bucket.
2. The reader has already extracted its signature.
3. The human names it and optionally writes a rule.
4. If the rule is just a name, the concept template is the selected signature; the threshold defaults to `0.3`.
5. If the rule is a predicate rule, the selected signature becomes the template and the rule becomes an additional filter; both must match.
6. If the rule is composed (`revolve(circle, diameter, 180)`), the teacher builds a composed concept (Section 12).
7. All bucket members matching the new concept are reclassified; the cluster is archived.

One-shot flow for a symbolic concept (e.g., a knight fork):

1. The human shows the board position and writes the rule.
2. The compiler validates it against the current position.
3. The concept is stored with its predicate AST.
4. Future positions are checked by the interpreter, not by a learned model.

Revision:

- The human may edit the rule, add positive examples, add negative examples, or delete the concept.
- Every revision creates a new version entry with a full previous snapshot.
- A deleted concept is marked `retired`, not physically removed, so old episodes remain explainable.

### 9.6 Concept revision and contradiction handling

Statuses:

| Status        | Meaning                                                                                                |
| ------------- | ------------------------------------------------------------------------------------------------------ |
| `active`      | Used for recognition.                                                                                  |
| `provisional` | Used, but matches are flagged and confidence is reduced.                                               |
| `disputed`    | Two concepts match, or repeated misclassification occurred; the object is not acted on until resolved. |
| `retired`     | Kept for history; not matched.                                                                         |

Transitions:

- `provisional → active`: validation passes and a human confirms.
- `active → disputed`: three misclassifications in 50 episodes, or a human correction, or a second concept within `0.05` confidence.
- `disputed → active`: human resolves or a new version passes validation.
- `active → retired`: human deletes.
- `retired → active`: human restores a prior version.

Conflict resolution order:

1. Higher recognition confidence.
2. Higher specificity (more constrained properties and signature channels).
3. Human choice.

If the top two remain within `0.05`, the object stays `DISPUTED` and the trace lists both concepts. The system does not silently pick one.

### 9.7 Discrepancy log and human retraining

The autonomous learning loop is removed in v1. ANYA stores episodes and DecisionTraces, but does not autonomously mine them for patterns or promote concepts. Domain behavior changes only through human edits to domain code (constraints, actions, reader, modes) and human-taught concepts.

Instead, ANYA logs discrepancies so a human can review them and retrain the system explicitly. A discrepancy is any case where ANYA's output disagreed with observed reality or human expectation:

- a misclassified or disputed object, or an Unknown Bucket cluster that a human later teaches;
- an agent or self-model prediction that did not match the observed action;
- a teacher rule rejected because it failed a positive example or matched a negative example;
- a constraint contradiction, constraint override, projection error, or entered fail-safe;
- a degraded reader frame or reader plugin failure;
- an induced concept with no executable rule (logged as `unruled_concept`,
  severity `info`) — it is never acted upon;
- a decision a human flags as wrong (action, mode, goal, or classification).

```python
class Discrepancy:
    id: str
    schema_version: int
    timestamp: float
    domain: str
    kind: str                  # misclassification | unknown_object | prediction_error | teacher_rejection | constraint_contradiction | constraint_override | projection_error | fail_safe | reader_failure | human_flag | unruled_concept
    severity: str              # info | warning | critical
    episode_id: str | None
    decision_trace_id: str | None
    expected: dict | None      # expected class, action, outcome, or rule result
    actual: dict | None        # what ANYA produced instead
    context: dict              # state_hash, object snapshot, concept versions, mode, candidates considered
    status: str = "open"       # open | reviewed | resolved | dismissed
    resolution: dict | None    # {kind: teacher_rule | concept_edit | constraint_edit | domain_code_edit | no_action, ref, note}
    reviewed_at: float | None
    reviewed_by: str | None
```

Rules:

- The log is append-only at `data/discrepancies.jsonl`, using the same JSONL envelope, atomic append, and corruption handling as episodes and traces.
- Logging never changes behavior. ANYA does not mine the log, promote concepts, or update weights from it.
- The human reviews open discrepancies, fixes the cause by editing domain code or teaching a concept with the Teacher (`compile_rule`), and marks the entry `resolved` with the resolution reference (concept version, constraint id, or code change).
- Equivalent repeated discrepancies are deduplicated or rate-limited and the log is bounded in size; full context is retrieved through the linked episode and DecisionTrace.
- Each DecisionTrace records the ids of any discrepancies it raised, so a human can jump from a trace to the log.
- The human retraining loop is: log → review → edit domain code or teach → replay the linked episode/trace → mark resolved or dismissed.

### 9.8 Persistence

```text
data/
├── concepts.json              # Object Book
├── agents.json                # agent and self models
├── unknown_bucket.json        # clusters and samples
├── goals.json                 # goal stack
├── constraints.json           # constraint definitions
├── modes.json                 # mode graph and definitions
├── episodes.jsonl             # append-only episodes
├── traces.jsonl               # append-only DecisionTraces
├── discrepancies.jsonl        # append-only discrepancies for human retraining
└── corruption.log             # quarantined records
```

Rules:

- Each JSON file is one object: `{"schema_version": 1, "record_type": "...", "updated_at": ..., "records": [...]}`.
- Each JSONL file starts with a header line (`{"schema_version": 1, "record_type": "..."}`) followed by one record per line.
- Writes are atomic: write to a temp file in the same directory, `fsync`, then `os.replace`. JSONL appends are flushed and `fsync`ed.
- Before a schema migration, copy the file to `<name>.bak`.
- On load, validate schema version, record type, required fields, and value ranges.
- A malformed line is skipped, written to `corruption.log`, and counted. The system continues with valid records.
- If a critical file (`concepts.json`, `constraints.json`, `modes.json`) cannot be loaded, the system enters `SAFE_MODE`: no concepts loaded, no actions except the fail-safe, and a human must acknowledge.
- If a newer schema version is found, refuse to load and report the version; never guess.
- The Associative Index is rebuilt from episodes at startup and its episode count is verified.

Python callables (goal predicates, constraint predicates, effects) are never persisted as code. Each is stored as `{registry_name, version, parameters}` and resolved from the domain registry on load. Teacher rule ASTs are stored as JSON nodes (`{op, args}`) and executed by the AST interpreter. Pickle and arbitrary code loading from data files are forbidden.

SQLite is **not** used in v1. JSON and JSONL are sufficient, human-readable, and dependency-free. This resolves the v1 contradiction between "SQLite or JSON-lines" and a file tree with no database module.

### 9.9 Error handling and recovery

```text
AnyaError
├── PerceptionError
├── ConceptError
│   └── TeacherError   # defined in core/teacher.py
├── PersistenceError
├── ProjectionError
├── PluginError
└── FailSafeRequired
```

| Error              | Behavior                                                                                                 |
| ------------------ | -------------------------------------------------------------------------------------------------------- |
| `PerceptionError`  | Mark the frame degraded; record the error; after 3 consecutive failures, call the fail-safe.             |
| `PluginError`      | Disable the plugin for the session; record it; enter `SAFE_MODE` if no other reader covers the modality. |
| `ConceptError`     | Reject the teacher edit; keep the previous version; report line/column or failing predicate.             |
| `PersistenceError` | Quarantine the unreadable record/file; continue with valid state; `SAFE_MODE` if critical.               |
| `ProjectionError`  | Reject the candidate; record the exception type and step; continue with other candidates.                |
| `FailSafeRequired` | Invoke the domain fail-safe hook (Section 19.5); record the reason and result.                           |

There is no bare `except: pass`. Every caught exception is either handled with a defined policy or re-raised.

---

## 10. Atomic Action Primitives and Action Schemas

### 10.1 Canonical primitives

| Primitive     | Parameters                     | Meaning                                                        |
| ------------- | ------------------------------ | -------------------------------------------------------------- |
| `move`        | object, target_state, duration | Change the object's location/state along a domain path.        |
| `rotate`      | object, axis, angle            | Change orientation, frame, or order.                           |
| `scale`       | object, factor                 | Change extent, granularity, or resolution.                     |
| `stop`        | object                         | End progression or hold the current state.                     |
| `attach`      | object_a, object_b             | Form a composition or membership link.                         |
| `detach`      | object_a, object_b             | Break a composition or membership link.                        |
| `insert`      | object_a, object_b             | Place `object_a` inside the structure or container `object_b`. |
| `mode_switch` | current_mode, target_mode      | Change the active operational regime.                          |

These eight are the portable core vocabulary. A domain may register additional primitives; every primitive, core or custom, must declare parameters, preconditions, effects, cost, and trace fields. The core never assumes geometry. The geometric semantics in Section 10.2 are the physical/visual profile's instantiation; a non-physical domain supplies its own semantics for the primitives it supports.

### 10.2 Primitive semantics

The semantics below define the **physical/visual profile** (the reference instantiation used by AV and geometry/teaching). A non-physical domain declares its own semantics for each primitive it supports in its DomainProfile; the core never assumes geometry, velocity, mass, or aperture.

**`move`** (physical profile)

- Continuous domains: interpolate position over `duration` using a trapezoidal velocity profile; check collisions at every substep.
- Discrete domains: move to the target cell in one step; `duration` is measured in steps.
- The object's trajectory is updated.

**`rotate`** (physical profile)

- Change orientation around the given axis.
- Recompute the object's OBB and re-check collisions.
- In 2D, the axis is the z-axis; in 3D, any unit axis.

**`scale`** (physical profile)

- Allowed only if the concept has `scalable = true`; otherwise the schema is invalid.
- Mass scales as `factor^3` in 3D and `factor^2` in 2D.
- Recompute collision geometry and re-check.

**`stop`** (physical profile)

- Set velocity to zero.
- The deceleration is limited by `max_deceleration`; if the object cannot stop before a collision, the action is infeasible.
- In discrete domains, `stop` means "do not move this step".

**`attach`** (physical profile)

- Create an `Attachment` record: `{id, object_a, object_b, rigid: true, created_at}`.
- Both objects must allow attachment; incompatible materials reject the action.
- Attached objects move as one rigid body until detached.

**`detach`** (physical profile)

- Remove the attachment.
- Both objects retain their velocity at the moment of detachment.
- Re-check collisions immediately after detachment.

**`insert`** (physical profile)

- Move `object_a` along the insertion axis through `object_b`'s opening.
- At every substep, check `object_a.cross_section <= object_b.aperture`.
- If the fit fails, reject with the measured cross-section and aperture.
- The elephant-through-needle example is just one instance of this primitive; it is not a special case in the core.

**`mode_switch`** (all profiles)

- Allowed only if the domain's mode graph contains the edge `current_mode → target_mode`.
- State that carries over: ego state, time, active goals, constraints, memory, and agent models.
- State that is swapped: mode-specific objects, action schemas, and constraints.
- The goal's `mode` field is updated.
- A mode switch is recorded in the trace with the reason and the triggering violation.

### 10.3 Action schema

```python
class ActionSchema:
    name: str
    primitive: str                  # one of the canonical primitives
    parameters: dict                # {name: type}
    preconditions: list[Predicate]
    effects: list[Effect]
    cost_spec: dict                 # weights and normalization for Section 10.4
    supported_domains: list[str]
```

A `Predicate` is a function `(world, binding) -> (bool, reason_string)`. A false predicate must return a human-readable reason with the values that failed.

An `Effect` is a function that mutates the Thought Copy only.

Example (chess):

```python
ActionSchema(
    name="move_piece",
    primitive="move",
    parameters={"piece": "ObjectId", "from_square": "Square", "to_square": "Square",
                "promotion": "Optional[PieceType]"},
    preconditions=[
        piece_at("from_square", belongs_to="side_to_move"),
        destination_not_friendly("to_square"),
        path_clear("from_square", "to_square"),
        king_not_in_check_after("from_square", "to_square"),
    ],
    effects=[
        move_piece("from_square", "to_square"),
        capture_if_present("to_square"),
        update_castling_rights(),
        switch_side_to_move(),
    ],
    cost_spec={"base": 1.0, "heuristic": "domain"},
    supported_domains=["chess"],
)
```

### 10.4 Cost

```text
cost = w_progress * (1 - goal_progress)
     + w_time     * (duration / horizon)
     + w_distance * (distance / max_distance)
     + w_risk     * risk
     + w_energy   * energy
```

- Components are normalized to `[0, 1]`.
- Domain weights sum to `1.0`; the cost is `[0, 1]`.
- `risk` is the maximum collision probability proxy from the projection, not a learned score.
- Chess default: `base = 1.0` plus an optional domain heuristic; time, distance, and energy are zero.
- The breakdown is stored in the trace. Cost never overrides feasibility or constraint violation (Section 8.8).

### 10.5 Primitive support by domain

| Domain              | Supported primitives                    | Notes                                                                     |
| ------------------- | --------------------------------------- | ------------------------------------------------------------------------- |
| Chess               | `move`                                  | All other primitives are unsupported and rejected at schema validation.   |
| AV                  | `move`, `rotate`, `stop`, `mode_switch` | `attach`, `detach`, `insert`, `scale` are unsupported.                    |
| Geometry / teaching | all eight                               | Used for composition examples and physical reasoning.                     |
| Any other domain    | declared subset + custom primitives     | The profile supplies semantics; unsupported core primitives are rejected. |

A domain declares its supported subset in configuration. Using an unsupported primitive is a schema error, not a silent no-op. The primitives remain canonical because new domains (robotics, 3D geometry) may use the full set.

---

## 11. Signature Channels and Extraction

Every object carries zero or more signature channels declared by its DomainProfile. A channel is a named fixed-length float vector in `[0, 1]` with a validity flag, a metric, and a weight. A missing channel is `None`, never a zero vector that could falsely match a real object. Symbolic domains may declare no channels and match exact tokens or predicates instead.

The visual profile declares three channels: shape, movement, and acceleration. Their extraction pipelines follow.

### 11.1 Visual shape channel (41 values)

Extraction pipeline:

1. **Contour.** Grayscale → Gaussian blur (σ = 1.5) → Canny (low 50, high 150) → external contours. Keep the largest contour per segmented region above `min_area`.
2. **Resample.** Resample the closed contour to 128 points equally spaced by arc length.
3. **Normalize.** Translate the centroid to the origin. Scale by the RMS radius `sqrt(mean(|z|^2))`. Orientation canonicalization is optional because the descriptor magnitudes below are rotation-invariant.
4. **Fourier descriptors.** Compute `Z_k = Σ z_n exp(-2πikn/N)` for `k = 1..16`. Take `|Z_k|`, normalize by `max(|Z_1|, ε)`, and clip to `[0, 1]`.
5. **Hu moments.** Compute the seven Hu invariants. Transform each as `h' = sign(h) * log10(1 + |h|)`, then map with the fixed range `[-10, 10]` to `[0, 1]` and clip.
6. **Curvature histogram.** Compute the turning angle between consecutive resampled segments. Bin into 16 equal bins over `[-π, π]`. Normalize counts by 128.
7. **Aspect and fill.** Aspect ratio = `min(w, h) / max(w, h)`. Fill ratio = `contour_area / convex_hull_area`.

| Component                     | Length | Description                                  |
| ----------------------------- | ------ | -------------------------------------------- |
| Fourier descriptor magnitudes | 16     | First 16 harmonics, normalized by the first. |
| Hu moment invariants          | 7      | Log-scaled and mapped to `[0, 1]`.           |
| Curvature histogram           | 16     | Distribution of turning angles.              |
| Aspect ratio, fill ratio      | 2      | Bounding box and convex hull ratios.         |
| **Total**                     | **41** |                                              |

### 11.2 Visual movement channel (52 values)

Input: a trajectory of at least 8 `(t, x, y)` samples. If fewer, the movement signature is invalid.

Pipeline:

1. **Smooth.** Savitzky–Golay, window 5, order 2 (pure-Python coefficients), or a 3-point moving average if the trajectory is short.
2. **Resample.** Resample by arc length to **16 points**. This yields `16 × 2 = 32` values. (The v1 table said "32 points" but counted 32 values; this revision fixes the inconsistency.)
3. **Normalize.** Translate the start to the origin. Rotate so net displacement aligns with `+x`. Scale by path length; if path length is below `ε`, all values are zero and the object is marked stationary.
4. **Velocity profile.** Speed at 8 equal time segments, normalized by maximum speed.
5. **Curvature profile.** Heading change per unit arc length at 8 equal arc-length segments, normalized to `[0, 1]`.
6. **Endpoints.** Start direction `(cos θ0, sin θ0)`, end direction `(cos θ1, sin θ1)`, and net displacement `(dx/L, dy/L)`. Four values.

| Component                             | Length | Description                                    |
| ------------------------------------- | ------ | ---------------------------------------------- |
| Resampled trajectory                  | 32     | 16 points × `(x, y)`, normalized.              |
| Velocity profile                      | 8      | Speed at 8 equal time segments.                |
| Curvature profile                     | 8      | Curvature at 8 equal arc-length segments.      |
| Start/end direction, net displacement | 4      | Direction cosines and normalized displacement. |
| **Total**                             | **52** |                                                |

### 11.3 Visual acceleration channel (20 values)

Pipeline:

1. **Finite differences.** From the smoothed velocity samples, `a_t = (v_t - v_{t-1}) / Δt`.
2. **Acceleration profile.** Mean `|a|` in 8 equal time segments, normalized by maximum.
3. **Jerk profile.** `j_t = (a_t - a_{t-1}) / Δt`; mean `|j|` in 8 equal segments, normalized by maximum.
4. **Phase fractions.** Assign each sample to exactly one class in this order; the four fractions sum to `1.0`:
   - stationary: `|v| < ε_v`;
   - decelerating: not stationary and `a · v < 0`;
   - constant velocity: not stationary, not decelerating, and `|a| < ε_a`;
   - constant acceleration: all remaining samples (`|a| >= ε_a`).

| Component            | Length | Description                                                         |
| -------------------- | ------ | ------------------------------------------------------------------- |
| Acceleration profile | 8      | Mean acceleration magnitude per segment.                            |
| Jerk profile         | 8      | Mean jerk magnitude per segment.                                    |
| Phase fractions      | 4      | Stationary, constant velocity, constant acceleration, decelerating. |
| **Total**            | **20** |                                                                     |

### 11.4 Validity and normalization

- `signature_valid` records which signatures are usable.
- A signature with insufficient data is `None` and excluded from matching.
- All components are clipped to `[0, 1]` after normalization.
- Stationary objects have a valid movement signature of zeros and an acceleration signature dominated by the stationary phase; they are not treated as missing.
- A zero vector is never used as a placeholder for an unknown signature.

### 11.5 Matching metric

Per signature channel:

```text
distance = sqrt( Σ w_i * (a_i - b_i)^2 / Σ w_i )
confidence = 1 - min(1, distance / concept.distance_threshold)
```

- Only valid components participate.
- Default weights are equal; per-concept overrides are allowed.
- Combined confidence is the weighted average over valid signature channels, using `signature_weights`.
- If no signature type is valid, combined confidence is `0.0`.
- Default `distance_threshold = 0.3`; default `min_confidence = 0.5`.

### 11.6 State and action hashes

`state_hash` is deterministic and excludes derived or volatile fields:

```python
canonical = {
    "domain": domain,
    "time_model": time_model,
    "step": step,
    "mode": mode,
    "side_to_move": side_to_move,      # if applicable
    "objects": [
        {
            "id": o.id,
            "class": o.class_name,
            "agent_id": o.agent_id,
            "domain_state": profile.canonical_state(o.domain_state),   # profile-defined canonicalizer
            "state": o.state,
        }
        for o in sorted(world.objects.values(), key=lambda x: x.id)
    ],
}
state_hash = sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
```

Excluded from the hash: salience, recognition confidence, memory links, trace ids, relations, `WorldState.deductions` (they are derived observations), and any derived value.

`action_hash` uses the same canonical JSON approach over `{schema, parameters, agent_id}`.

`pattern_key` is domain-defined:

- chess and tic-tac-toe: `state_hash`;
- AV: a quantized string `(relative_lane, relative_speed, relative_distance, ego_last_action)`.

---

## 12. Concept Composition

### 12.1 Operators

| Operator    | Parameters                     | Example                  | Generator semantics                                                                                  |
| ----------- | ------------------------------ | ------------------------ | ---------------------------------------------------------------------------------------------------- |
| `revolve`   | base, axis, angle              | circle → sphere          | Revolve the base contour around the axis in `N` steps; the 2D silhouette is the base for every view. |
| `extrude`   | base, path, length             | circle → cylinder        | Sweep the base along a straight path; the silhouette is the base plus parallel sides.                |
| `stack`     | base, count, scale_factor      | circle → cone            | Stack scaled copies of the base; the silhouette tapers linearly.                                     |
| `translate` | base, vector                   | line → plane             | Translate the base along a vector; the result is a swept surface.                                    |
| `combine`   | concept_a, concept_b, relation | car + lane → car_in_lane | Combine two concepts with a named relation; no new geometry is generated.                            |

### 12.2 Composed concept record

```python
class ComposedConcept(Concept):
    bases: list[str]
    operator: str
    parameters: dict
    generator_spec: dict          # how to sample the family
    recognizer_spec: dict         # how to match a signature against the family
    inherited_properties: dict
    overrides: list[str]
```

### 12.3 Recognition algorithm

1. Match the base concept first. If the base does not match above `min_confidence`, the composed concept does not match.
2. Sample the operator parameter grid. Default: 16 samples per parameter within the taught range. Taught ranges: `revolve` angle `[0, 2π]`; `extrude` length `[0.5×, 2×]` of base size; `stack` count `[2, 16]`; `translate` vector components `[-1×, +1×]` of base size; `combine` has no parameter grid (predicate-based only).
3. For each sample, generate the expected signature family:
   - Visual profile: 2D silhouette descriptors (Section 11.1 shape channel).
   - Board-game profile: symbolic descriptors = exact piece/stone tokens and board coordinates (no geometry).
   - For `combine`, skip signature generation; recognition is predicate-based: both base concepts must match and the named relation must hold.
4. For geometric operators, compute the minimum distance from the observed signature to the family. For `combine`, confidence is the minimum of the base confidences and the relation must be true.
5. Confidence is `1 - min(1, family_distance / threshold)`.
6. If only one view is available, mark `view_limited = true` and multiply confidence by `0.8`. Multi-view input uses the minimum distance across views.
7. Record the best-matching parameter sample in the trace, so the recognition is explainable ("matched a sphere at revolution angle 180°, radius ratio 1.0").

This resolves the circularity in v1: the recognizer does not call an undefined "generated family"; it samples a declared parameter grid and compares against generated signatures.

### 12.4 Inheritance

- A composed concept copies base properties, then applies explicit overrides.
- A sphere inherits circle properties (roundness, smooth boundary) and adds revolution properties (3D symmetry, no edges).
- A cylinder inherits circle properties and adds extrusion properties (parallel sides, two circular faces).
- If a base property conflicts with another base and no override is declared, the composed concept is invalid; the teacher must resolve it.
- Status is the minimum of the base statuses. If a base changes, the composed concept is revalidated.
- Composition history is stored, so thinking about a sphere can invoke the `revolve` operation that created it.

---

## 13. Goals

### 13.1 Goal record

```python
class Goal:
    id: str
    description: str
    predicate: Callable[[WorldState], bool] | dict     # runtime callable, or persisted as {registry_name, version, parameters}
    priority: float                             # higher = more important
    deadline: float | None
    parent_goal: str | None
    mode: str                                   # mode id this goal belongs to
    status: str                                 # active | satisfied | abandoned | failed
    created_by: str                             # human | context | engine
    created_at: float
    success_condition: str
    failure_condition: str | None
```

### 13.2 How goals are set

1. **Domain configuration.** Each domain declares its initial goals (e.g., chess: win; tic-tac-toe: win; AV: reach destination).
2. **Human input.** A human can push, edit, or cancel a goal at any time.
3. **Context rules.** A context fact may inject a goal (e.g., `arrive_by = 18:00`).
4. **Engine decomposition.** A domain supplies decomposition rules such as:
   - "reach destination" → "take tube" → "walk to station";
   - "win game" → "achieve material advantage" or "mate the king".
     A child goal inherits `parent_goal`, the same priority, and the current mode.

### 13.3 Goal stack ordering

Active goals are ordered by:

1. `priority` descending;
2. `deadline` ascending (earlier first);
3. `created_at` ascending (older first);
4. `id` lexicographic.

The top active goal supplies `relevance_to_goal` for salience. Lower goals remain soft preferences in the cost function; they do not silently disappear.

### 13.4 Goal conflict resolution

Two goals conflict when satisfying one makes the other's predicate false.

Resolution order:

1. Higher priority wins.
2. If priorities are equal, earlier deadline wins.
3. If deadlines are equal, earlier creation wins.
4. If still equal, the conflict is surfaced to the human and the engine continues with the first goal in deterministic order; the trace marks `goal_conflict = true`.

A goal is never silently abandoned because another goal is more convenient.

### 13.5 Goal lifecycle

- `active`: currently pursued.
- `satisfied`: predicate true; popped from the stack; the next goal activates.
- `abandoned`: the human cancelled it, or plan abandonment removed its mode.
- `failed`: no candidate could satisfy it, or its deadline passed.
- A failed top goal triggers the abandonment path in Section 8.7. If an alternative mode exists, a new sub-goal is pushed for that mode.

### 13.6 Goals versus constraints

- **Hard constraints filter.** A candidate that violates a hard constraint is infeasible, regardless of goal priority.
- **Goals rank.** Among feasible candidates, the goal supplies `goal_progress`, which lowers cost.
- **Soft constraints penalize.** They increase `total_violation`; a high-weight soft constraint can push every candidate in a mode over the abandonment threshold, as in the ex's-house example.
- A goal cannot override a hard constraint. A human may disable a constraint, but that is an explicit edit with a trace, not an implicit goal override.

### 13.7 Goal.mode and mode switches

- `Goal.mode` must be a valid mode id (Section 18.3).
- A `mode_switch` updates the active goal's mode and activates the mode-specific goal set.
- State carried across the switch: position, time, goals, constraints, memory, agent models.
- State swapped: mode-specific objects, action schemas, and constraints.
- If the target mode has no active goal, the switch is invalid and is rejected with a trace.

---

## 14. Constraints

### 14.1 Constraint record

```python
class Constraint:
    id: str
    category: str             # domain-defined; physical profile uses physical | contextual | personal
    scope: str                # object | route | action | global
    predicate: Callable[[WorldState, Candidate], float] | dict   # runtime callable, or persisted as {registry_name, version, parameters}
    weight: float             # 0.0 - 1.0
    hard: bool
    enabled: bool
    source: str               # domain | human | context_feed
    description: str
    applies_to: list[str]     # object classes, agent ids, modes, or route tags
    created_at: float
    version: int
```

`violation = 0.0` means satisfied; `violation = 1.0` means fully violated. Predicates must be deterministic and return the measured values used in the trace.

### 14.2 Hard versus soft

- **Hard constraint:** any violation `> 0` makes the candidate infeasible. Examples: physical collision, red light, out-of-bounds move, entering a hard no-go zone.
- **Soft constraint:** contributes `weight * violation` to the normalized total. Examples: avoid the ex's neighborhood (weight `0.95`), prefer a smoother route, avoid a protest area when it is not physically blocked.

The `hard` flag is independent of `category`. A personal constraint can be hard if the human marks it so; a structural constraint can be soft if the domain says so (rare, but allowed). The core interprets only the `hard` flag; the category names are profile-defined.

### 14.3 Precedence

For the physical profile:

1. Hard constraints in category `physical`.
2. Hard constraints in category `contextual`.
3. Hard constraints in category `personal`.
4. Goal priority and progress.
5. Soft constraints, combined by normalized weighted violation.

Another domain supplies its own category order in the DomainProfile. The core rule is invariant: every hard constraint is applied before goals and soft constraints.

Candidate comparison always checks feasibility first, then total violation, then cost (Section 8.8). This means a high-weight soft personal constraint can reject a route even when the goal is urgent, but a hard structural constraint always wins over everything.

### 14.4 Normalized violation

```text
raw_violation = Σ (weight_i * violation_i)
total_violation = raw_violation / Σ weight_i        # [0, 1]
```

- Only enabled constraints that apply to the candidate are included.
- If no soft constraint applies, `total_violation = 0.0`.
- The trace records each constraint id, category, hard flag, weight, violation, and contribution.
- `abandonment_threshold` defaults to `0.8` and is configurable per domain.

### 14.5 Contradiction handling

If two hard constraints make every candidate infeasible (e.g., "must enter zone A" and "must not enter zone A"), the engine:

1. records both constraints and the contradiction;
2. does not pick one arbitrarily;
3. calls the fail-safe hook or asks the human, as the domain declares.

A contradictory constraint set is a configuration error that must be surfaced, not hidden.

### 14.6 Sources and lifecycle

- `human`: created or edited by a human; versioned; can be hard or soft.
- `context_feed`: created by a context rule; valid only while the fact is valid.

Constraints can be added, edited, disabled, or deleted. Every change creates a version entry and is recorded in the trace of the next decision.

### 14.7 Examples (physical profile)

| Constraint                       | Category   | Hard | Weight | Violation                                             |
| -------------------------------- | ---------- | ---- | ------ | ----------------------------------------------------- |
| `gap_width >= vehicle_width`     | physical   | yes  | 1.0    | `max(0, (vehicle_width - gap_width) / vehicle_width)` |
| `not in_zone(protest_zone_7)`    | contextual | yes  | 1.0    | `1.0` inside, else `0.0`                              |
| `not in_zone(ex_residence_zone)` | personal   | no   | 0.95   | `1.0` inside, else `0.0`                              |
| `prefer_highway`                 | personal   | no   | 0.2    | `0.0` on highway, `0.5` otherwise                     |

---

## 15. Time Model and Control Loop

### 15.1 Time model record

```python
class TimeModel:
    kind: str                    # discrete | continuous | event
    step: float                  # one progression unit (seconds, ply, event index, ...)
    horizon: int                 # steps or seconds
    perception_hz: float
    decision_hz: float
    actuation_hz: float
    max_snapshot_age: float
    max_plan_age: float
    max_deceleration: float
```

### 15.2 Discrete and event domains

- A discrete domain advances by one action or tick; chess and tic-tac-toe are reference examples.
- Chess: one ply = one step; horizon default 4 plies.
- An event domain advances when a declared event occurs; `step` is the event index and ordering is event time, then event id.
- `duration` is measured in progression units.
- Positions snap to the domain's discrete coordinates.
- Velocity and acceleration are derived per step if the profile needs them; otherwise they are zero.
- Turn order is `alternating` or `event`.

### 15.3 Continuous domains

AV is the reference continuous profile.

- AV: `Δt = 0.1 s`; horizon default 5 s (50 steps).
- Integration:
  `x_{t+1} = x_t + v_t Δt + 0.5 a_t Δt²`
  `v_{t+1} = v_t + a_t Δt`
- `move(duration)` uses a trapezoidal velocity profile bounded by `max_acceleration` and `max_deceleration`.
- Collisions are checked every `Δt`.
- If displacement in one step exceeds `0.5 * min_radius`, subdivide the step.
- Turn order is `simultaneous`.

### 15.4 Control cycle

```text
1. Acquire snapshot at t_perceive; assign snapshot_id.
2. If snapshot_age > max_snapshot_age: discard and re-perceive.
3. Inject valid context facts.
4. Think with the budget; produce a plan stamped with snapshot_id.
5. If plan_age > max_plan_age: discard and re-plan or fail-safe.
6. Execute the selected action at the next actuation tick.
7. Store the episode and emit the trace.
```

### 15.5 Stale data handling

- `snapshot_age = now - snapshot.timestamp`.
- `plan_age = now - plan.created_at`.
- AV defaults: `perception_hz = 20`, `decision_hz = 20`, `actuation_hz = 50`, `max_snapshot_age = 0.1 s`, `max_plan_age = 0.1 s`, `budget_ms = 50`.
- Chess/tic-tac-toe: event-driven, `max_snapshot_age = ∞` for the turn, `budget_ms = 1000`.
- If three consecutive snapshots are stale, call the fail-safe hook.
- A plan that references a stale `snapshot_id` is never executed.

### 15.6 Determinism

- Simulation uses a fixed `Δt` and a deterministic agent order (sorted by `agent_id`).
- Wall-clock budget is the only non-deterministic input. Tests use `max_projections` instead.
- Both the wall-clock result and the projection count are traced.

---

## 16. Object Model

### 16.1 Object record

```python
class Object:
    id: str
    previous_id: str | None
    class_name: str
    class_type: str                  # object | agent | context_fact | hazard
    agent_id: str | None

    signature: dict                  # channel name -> vector; visual keys: shape, movement, acceleration
    signature_valid: dict            # channel name -> bool

    domain_state: dict               # domain-defined canonical state (required)
    space: dict | None               # optional location/geometry; visual keys: position, orientation, size, frame
    kinematics: dict | None          # optional dynamics; visual keys: velocity, acceleration, trajectory
    material: dict | None            # optional physical attributes; visual keys: rigid, deformable, breakable

    relations: dict                  # derived each tick; not persisted as truth
    actions_allowed: list[str]       # action schema names valid for this object
    salience: float                  # [0, 1]
    recognition_confidence: float    # [0, 1]
    state: str                       # KNOWN | UNKNOWN | DISPUTED | LOST

    intentions: list[dict]           # derived from AgentModel.predict
    memory_links: list[str]          # episode ids
    constraints: list[str]           # constraint ids that apply
    attachments: list[str]           # attachment ids
    metadata: dict                   # domain-specific fields
    last_accessed: float

    # Inductive generalisation support (Section 28)
    supertype: str | None            # shared abstract type, e.g. "rigid_body"
    trajectory: list[dict]           # time-ordered (t, space, kinematics) snapshots, max 1024
```

The core reads `domain_state`; `space`, `kinematics`, and `material` are optional profile payloads. Code that needs a position or velocity reads it through the profile adapter, never by assuming those keys exist.

### 16.2 Stored versus derived fields

Stored: `id`, `previous_id`, `class_name`, `class_type`, `agent_id`, signatures, `domain_state`, and any non-empty `space`, `kinematics`, `material`, `actions_allowed`, `recognition_confidence`, `memory_links`, `constraints`, `attachments`, `metadata`, `supertype`, and `trajectory`. Optional physical fields are `None` for domains that do not use them.

Derived each tick or each projection step: `relations`, `intentions`. `salience` is computed at admission to working memory and cached on the object for that decision cycle; it is recomputed, never trusted across cycles. They are recomputed from current records; stale values are never trusted.

### 16.3 `actions_allowed`

- Populated when the object is created: take the concept's `allowed_actions`, filter by the domain's supported primitive subset and the current mode's action schemas.
- Repopulated when the mode changes or a concept version changes.
- Used by candidate generation (Section 8.3) to avoid considering impossible actions.
- An empty list means the object is passive (an obstacle) and can only be avoided, not acted on.

### 16.4 `memory_links`

- Updated when an episode is stored: append the episode id.
- Capped at 10,000 ids per object using least-recently-used eviction, so memory does not grow without bound.
- Used by associative activation. A link is evidence, not a conclusion.

### 16.5 `constraints`

- Updated when a constraint is created, edited, disabled, or when the object's class or mode changes.
- Contains ids only; the constraint definition lives in the constraint store.
- Recomputed after every persistence load to avoid stale ids.

### 16.6 Intentions

- Derived from the agent's policy prediction and domain inference rules.
- Each entry: `{goal_hint, predicted_action, confidence, basis}`.
- Empty for non-agent objects and unknown agents.
- Used for salience, trace, and agent modeling; never used as a hard fact.

### 16.7 Attachments

- `Attachment`: `{id, object_a, object_b, rigid, created_at}`.
- Attached objects move as one rigid body.
- `attach` and `detach` are the only primitives that change attachments.
- A collision check uses the combined shape.

### 16.8 Kinematics in non-continuous domains

- `kinematics` is optional.
- For chess/tic-tac-toe, velocity and acceleration are zero unless the domain derives them from consecutive positions.
- The `TimeModel.kind` determines which fields are meaningful. A non-continuous domain never reads continuous velocity as authoritative.

### 16.9 Object lifecycle

1. **Create:** reader emits an object with a new `object_id`; classification assigns `class_name` or `UNKNOWN`.
2. **Update:** tracker matches it to an existing track; position, kinematics, signatures, and relations update; `object_id` is stable.
3. **Lose:** `missed_frames > max_missed_frames`; state becomes `LOST`; memory links remain.
4. **Reacquire:** signature and position match; new `object_id` with `previous_id` pointing to the lost object; the AgentModel keeps the same `agent_id` if the actor is identifiable.
5. **Retire:** the object leaves the world; its episode links remain in memory.

---

## 17. Spatiotemporal (State-and-Progression) Thinking Process

The full decision loop:

```text
1.  Reader → objects with domain state, signatures, and optional location/kinematics/material.
2.  Context → ContextFacts injected; ContextRules produce constraints/goals.
3.  Salience → select objects and agents for working memory (capacity 7 ± 2).
4.  Associative activation → 3 hops, decay 0.5; related episodes, agents, and
    constraints enter working memory.
5.  Candidate generation → applicable schemas, parameter bindings, preconditions,
    cap 64, deterministic ordering.
6.  For each candidate:
      a. Copy the multi-agent world into a Thought Copy.
      b. Apply the candidate action to the ego.
      c. Advance the domain's progression N steps; every other agent advances by its policy.
      d. At each step, query memory: "Have I seen this state? What did this
         agent do before? What happened last time?"
      e. Run the domain conflict resolver and constraint checker.
      f. Record FEASIBLE or REJECTED with the exact reason, memory consulted,
         and constraint that fired.
7.  Compare candidates with the deterministic key in Section 8.8.
8.  If no candidate is feasible, or all exceed the abandonment threshold:
      abandon the plan tree and try an alternative mode.
9.  If an alternative mode has a feasible candidate, switch mode and re-project.
10. If no mode has a feasible candidate, call the domain fail-safe hook.
11. Store the full thought chain as an episode; update agent and self models.
12. Emit the structured DecisionTrace, including no-op and fail-safe decisions.
```

Progression is discrete for chess and tic-tac-toe, continuous for AV, and event-ordered for event domains. "All agents advance" means every independent actor advances on its own trajectory or policy during projection, not just the ego.

---

## 18. Domains as Layers

### 18.1 Domain table

| Domain    | Time       | Supported primitives                    | Modes                      | Unknown policy | Fail-safe                  | Policy features          | Context examples                                  |
| --------- | ---------- | --------------------------------------- | -------------------------- | -------------- | -------------------------- | ------------------------ | ------------------------------------------------- |
| **Chess** | Discrete   | `move`                                  | `game`                     | `strict`       | Flag/resign with reason    | `state_hash`             | Clock, rating, tournament round                   |
| **AV**    | Continuous | `move`, `rotate`, `stop`, `mode_switch` | `drive`, `transit`, `walk` | `cautious`     | Controlled stop + handover | Quantized relative state | Date, protest, road closure, personal avoid zones |

### 18.2 Domain contract

A domain supplies:

```text
domains/<name>/
├── reader.py        # PerceptionPlugin implementation
├── objects.py       # object classes, properties, allowed actions
├── actions.py       # ActionSchemas, preconditions, effects, costs
├── policy.py        # policy features and fallback predictors
├── modes.py         # Mode records and the mode graph
├── constraints.py   # physical, contextual, personal constraints
├── fail_safe.py     # FailSafeHook implementation
└── config.py        # weights, thresholds, time model, unknown policy
```

The core imports only the interfaces. A domain never imports another domain.

### 18.3 Mode record

```python
class Mode:
    id: str
    domain: str
    active_object_classes: list[str]
    action_schemas: list[str]
    constraints: list[str]
    entry_conditions: list[Predicate]
    exit_conditions: list[Predicate]
    fail_safe: str                 # fail-safe hook name
    allowed_transitions: list[str] # target mode ids
```

Examples for AV:

- `drive`: car, lane, pedestrian, barrel, protest crowd; actions `move`, `rotate`, `stop`; constraints include traffic rules and personal avoid zones.
- `transit`: station, train, ticket, platform; actions `move`, `wait`, `board` (a composed `move`); constraints include schedule and personal avoid zones.
- `walk`: pedestrian ego, sidewalk, crossing; actions `move`, `stop`; constraints include crossing rules.

A `mode_switch` is valid only along `allowed_transitions`. State carried over is defined in Section 10.2.

### 18.4 Domain specifics

**Domain maturity:** The domain profiles described here (chess, AV) are
**reference implementations** created to prove ANYA's domain-neutrality. They
are **not hardened production systems** — they demonstrate how the same five
core blocks can be applied to different problem areas.

**Chess**

- Reader: board array → piece objects; squares as positions; `ego` and `opponent`.
- Object Book: pawn, knight, bishop, rook, queen, king, plus taught patterns (fork, pin, discovered attack).
- Action schema: `move_piece`; preconditions include path clear, king safety, turn ownership.
- Opponent model: exact `state_hash` patterns; strategy shifts logged when the opponent deviates twice.
- Fail-safe: if no legal move, flag/resign with the reason and the checked king.

**AV**

- Reader: camera/lidar frames → car, pedestrian, lane, barrel, protest crowd; classical signatures.
- Object Book: the above plus context facts and hazards.
- Action schemas: `move`, `rotate`, `stop`, `mode_switch`; `insert` and `attach` are unsupported.
- Opponent models: quantized relative-state patterns; fallback is constant velocity.
- Constraints: traffic rules (hard), protest zones (hard contextual), personal avoid zones (soft personal, high weight).
- Fail-safe: controlled stop in the current lane, hazard lights, human handover after 10 s stopped.

### 18.5 Adding a domain

1. Write the reader plugin.
2. Define object classes and signatures.
3. Write action schemas from the canonical primitives.
4. Define modes and the mode graph.
5. Define constraints and weights.
6. Implement the fail-safe hook.
7. Provide configuration: time model, unknown policy, salience/cost weights, thresholds.
8. Run the foundation exit criteria against the new domain.

The five core blocks are not edited.

---

## 19. Failure Handling, Concurrency, and Determinism

### 19.1 Error hierarchy

See Section 9.9. Every error has a defined policy; no bare `except: pass`.

### 19.2 Plugin failures

- A plugin exception is caught and recorded.
- The frame is marked `degraded`.
- After 3 consecutive degraded frames, the fail-safe is invoked.
- A plugin that fails at startup is disabled; if it was the only reader for a modality, the system enters `SAFE_MODE`.

### 19.3 Persistence failures

- A malformed record is skipped and written to `corruption.log`.
- A critical file that cannot be loaded triggers `SAFE_MODE`.
- A newer schema version is refused, not guessed.
- A backup is made before migration; migration failure restores the backup.

### 19.4 Concurrency model

- The core is **single-threaded and synchronous** per session. This preserves determinism and makes traces reproducible.
- Perception and actuation adapters may run in separate threads or processes, but they exchange **immutable snapshots** through a queue.
- The Thought Engine never mutates shared world state; it mutates only its Thought Copy.
- Candidate projection is sequential in v1. If parallel projection is added later, results are merged in deterministic candidate order.
- AV real-time behavior is simulated with a fixed timestep in v1. A threaded real-time adapter is a later optimization, not a change to the core.

### 19.5 Fail-safe hook

```python
class FailSafeHook:
    name: str

    def on_no_feasible_action(self, world, trace, reason) -> "FailSafeResult":
        ...

class FailSafeResult:
    action: Action | None
    mode: str
    handover: bool
    stop: bool
    message: str
```

Defaults:

| Domain | Fail-safe behavior                                                                              |
| ------ | ----------------------------------------------------------------------------------------------- |
| Chess  | Flag/resign with the reason and the position; no illegal move is ever emitted.                  |
| AV     | Controlled stop in the current lane, hazard lights, human handover after 10 s stopped.          |
| Any    | If the hook itself raises: AV performs an emergency stop; board games emit no move and a trace. |

The hook receives the full world snapshot, the trace so far, and a reason string. It must return a result, never `None`.

### 19.6 Determinism rules

- Sort all dictionaries by id before iteration when order affects output.
- Use fixed `Δt`; no random sampling in candidate generation or projection.
- Wall-clock budget is the only non-deterministic stop condition; tests use `max_projections`.
- Ties break by explicit keys, never by hash order or insertion order.
- Every trace includes the configuration hash, so two runs can be compared.

---

## 20. Example Walkthroughs

### Example A — Chess opponent modeling and adaptation

- Memory: `Opponent_White` played the Sicilian in 3 past games.
- Current game: `1.e4 c5 2.Nf3 d6` (expected), then `3...Nc6` instead of `3...a6`.
- Associative activation: "Opponent used this line in Game #7, then launched a kingside attack." Working memory activates king safety, queenside structure, and episode #7.
- Projection: 4 plies ahead with the opponent's new piece placement; policy predicts `...Bg4` and `...Qd7` from the pattern table.
- Rule: king safety is a hard precondition; the projected kingside attack raises `threat_level`.
- Result: the plan shifts from queenside expansion to a center counter-attack. The trace shows the memory, the predicted replies, and the exact projected line that changed the plan.

### Example B — Traffic, protest, ex's house, tube

- Ego car at origin; destination across town.
- Context: `date = Saturday`, `event = protest at zone_7` → `avoid(zone_7)` hard constraint; usual route blocked.
- Candidate Route B: fastest alternative, but passes `zone_3` (ex's residence). Constraint weight `0.95`; violation `1.0`; normalized total exceeds the abandonment threshold.
- Candidate Route C: longer, no violations, but projected arrival misses the goal deadline; goal-infeasible.
- The engine compares driving candidates. All either violate hard/soft constraints or miss the deadline.
- Plan abandonment: driving mode is discarded. Mode graph allows `drive → transit`.
- `mode_switch(transit)`: project station access, schedule, and personal constraints. No violation; feasible.
- Final action: take the tube. The trace lists Route B's rejection, Route C's cost, the abandonment, and the mode switch.

### Example C — Insert object through an opening

- Objects: A (width `2.0 m`, rigid), B (aperture `0.5 m`, rigid opening).
- Action: `insert(A, B)`, composed from `move` and `insert` primitives.
- Thought Copy: advance A toward B. At contact, check `A.cross_section <= B.aperture` at every substep.
- Memory: "The last 3 attempts to pass rigid objects through smaller apertures failed."
- Result: `REJECTED — cross-section 2.0 m exceeds aperture 0.5 m`, with the measured values and the memory consulted.
- The elephant-through-needle illustration is just one instance of `insert`; it is not a special case in the core.

### Example D — Circle becomes sphere, then cylinder

- Human teaches `circle` with one instance and the rule "closed round contour".
- Human explains `revolve(circle, diameter, 180°)`; the teacher builds a composed concept `sphere` with a generator and a recognizer.
- A sphere is recognized by matching the circle base and the revolution family; confidence includes the `view_limited` penalty when only one view exists.
- Human explains `extrude(circle, axis, length)`; the teacher builds `cylinder`. Its silhouette family includes the base circle plus parallel sides.
- Inheritance: sphere inherits circle roundness and adds 3D symmetry; cylinder inherits circle roundness and adds parallel sides and two faces.
- Thinking about a sphere invokes the `revolve` operation from memory; thinking about a cylinder invokes `extrude`.

### Example E — One-shot teaching: knight fork

- A human shows a position where a knight attacks queen and rook simultaneously, and writes the rule:
  ```text
  concept knight_fork:
    when attacks(queen) AND attacks(rook)
    actions [move]
    threshold 0.3
  ```
- The teacher compiles and validates the rule against the current position; positive examples match, negative examples do not.
- The concept `knight_fork` is created with `source = human_taught`.
- Future positions are checked by the interpreter against this rule, not by a learned model.

### Example F — One-shot teaching from the Unknown Bucket

- The AV reader sees 12 orange-and-white objects it cannot classify; they cluster in the bucket with radius `0.2`.
- The human selects one and writes:
  ```text
  concept construction_barrel:
    when shape_similar_to(cylinder, 0.25) AND has_colors(orange, white) AND material(rigid)
    properties size: 0.6m, rigid: true, breakable: false
    actions [move, stop]
    threshold 0.3
  ```
- The compiler validates the rule, matches the selected instance, and rejects if any negative example matches.
- The concept is created; all 12 bucket members and future similar objects are recognized. The cluster is archived.

---

## 21. File Structure

```text
anya/
├── core/
│   ├── __init__.py
│   ├── object.py            # Object record, lifecycle
│   ├── signature.py         # signatures, extraction, distance metric, hashes
│   ├── tracking.py          # tracks, object permanence, agent ids
│   ├── relations.py         # derived relations
│   ├── reader.py            # Block 1 plugin interface
│   ├── book.py              # Block 2 Object Book, matching, versioning
│   ├── copy.py              # Block 3 Thought Copy, conflict resolver
│   ├── engine.py            # Block 4 working memory, chaining, projection, abandonment
│   ├── policy.py            # AgentModel, prediction, intentions
│   ├── goal.py              # Goal, GoalStack, conflict resolution
│   ├── constraint.py        # Constraint, hard/soft, weighted evaluation
│   ├── mode.py              # Mode, mode graph, mode_switch
│   ├── memory.py            # Block 5 episodes, associative index, self model, discrepancy log
│   ├── teacher.py           # rule parser/compiler, one-shot teaching
│   ├── persistence.py       # JSON/JSONL, migrations, corruption handling, discrepancy log storage
│   └── errors.py            # error hierarchy
├── domains/
│   ├── chess/
│   │   ├── reader.py
│   │   ├── objects.py
│   │   ├── actions.py
│   │   ├── policy.py
│   │   ├── modes.py
│   │   ├── constraints.py
│   │   ├── fail_safe.py
│   │   └── config.py
│   └── av/                  # same file set
├── trace/
│   └── log.py               # structured DecisionTrace, JSONL, human renderer
├── tests/
│   ├── test_signatures.py
│   ├── test_tracking.py
│   ├── test_relations.py
│   ├── test_copy.py
│   ├── test_engine.py
│   ├── test_policy.py
│   ├── test_teacher.py
│   ├── test_persistence.py
│   └── domains/
├── config/
│   └── settings.py
└── main.py
```

Dependencies: Python standard library only. Optional NumPy/OpenCV for classical array and image math in the AV reader; no ML models.

---

## 22. Build Sequence

Phases 1–5 are domain-neutral. Phases 6–9 are reference profiles that prove the contracts; passing them is evidence, not the definition of the framework.

Each phase has an exit criterion before the next begins.

1. **Core object record + signature schema + extraction + relations + tracking.**
   Exit: the declared signature channels produce stable vectors; translation/rotation/scale invariance test passes for the visual profile; a moving track keeps its id across frames.
2. **Object Book + persistence.**
   Exit: concepts save/load; matching returns MATCH, UNKNOWN, and DISPUTED correctly; version history rolls back.
3. **Memory System + persistence.**
   Exit: episodes append and reload; associative index rebuilds; agent/self models update; corpus survives a restart.
4. **Thought Copy + conflict resolver.**
   Exit: mutating the copy never affects the original; physical-profile cases (rigid-rigid, rigid-deformable, same-agent, ego-vs-opponent) behave as specified.
5. **Thought Engine + goal/constraint/mode + trace.**
   Exit: working memory, 3-hop activation, N-step multi-agent projection, context injection, constraint override, plan abandonment, think-time budget, and structured trace all work on a scripted multi-agent scenario.
6. **Chess reader.**
   Exit: board array → correct objects, positions, ownership, and relations; signatures marked invalid.
7. **Chess domain.**
   Exit: legal move generation, opponent modeling, Sicilian adaptation scenario, fail-safe, and explainable rejection.
8. **Unknown Bucket + Teacher.**
   Exit: one explanation of one bucket item classifies the whole cluster and a new, different-looking instance; invalid rules are rejected with line/column.
9. **AV domain.**
    Exit: classical shape/movement/acceleration recognition, multi-agent traffic, context/protest/personal constraints, drive → transit abandonment, controlled-stop fail-safe.
10. **Human teaching (one-shot).**
    Exit: the teacher compiles a structured rule, tests positive and negative examples, rejects invalid rules with line/column, and adds the concept to the Object Book. No autonomous mining or promotion occurs.
11. **Discrepancy log and human retraining.**
    Exit: misclassifications, prediction errors, rejected rules, and fail-safes append structured discrepancies with episode and trace links; a human can review them, teach or edit domain code, and mark them resolved. Logging changes no behavior.

---

## 23. Exit Criteria (Foundation)

### Object and signatures

- [ ] `Object` stores id, class, agent id, signatures, `domain_state`, and optional `space`, `kinematics`, `material`, relations, allowed actions, `recognition_confidence`, `state`, memory links, constraints, attachments.
- [ ] The visual profile produces shape 41 values, movement 52, acceleration 20; validity masks work. A non-visual profile supplies its own channels or none.
- [ ] Signatures are stable under translation, rotation, and scale for the same category.
- [ ] `state_hash` is deterministic and excludes volatile fields.
- [ ] Tracking keeps `object_id` stable and assigns `agent_id` correctly; lost/reacquire works.

### Object Book and memory

- [ ] Concepts save/load with schema versioning and full version history.
- [ ] Matching returns MATCH, UNKNOWN, and DISPUTED deterministically.
- [ ] Composed concept recognition works for sphere and cylinder without circular definitions.
- [ ] Episodes append, reload, and index; associative activation returns explainable links.
- [ ] Agent and self models store observations, predict, and log strategy shifts.
- [ ] Unknown Bucket clusters, merges, splits, surfaces ready clusters, and archives taught clusters.

### Thought Copy and Thought Engine

- [ ] Deep copy is independent; mutating the copy never affects the original.
- [ ] Working memory respects capacity and records admission/eviction.
- [ ] Associative chaining activates at least two related items within 3 hops at decay 0.5.
- [ ] N-step projection advances all agents, not just the ego, through the profile's state space and progression.
- [ ] Agent policy predictions have a stated basis; unknown agents use fallback.
- [ ] Context injection can invalidate a plan mid-thought and trigger re-evaluation.
- [ ] Hard constraints filter; soft constraints combine; abandonment threshold works.
- [ ] All eight primitives are implemented and composable; unsupported primitives are rejected per domain.
- [ ] Conflict resolver handles the physical profile's rigid-rigid, rigid-deformable, same-agent, ego-vs-opponent, and non-ego events, and a non-physical profile's registered conflicts.
- [ ] Candidate generation is deterministic, capped, and traceable.
- [ ] Candidate comparison uses the lexicographic key; cost breakdown is traced.
- [ ] Plan abandonment switches modes (drive → transit) and fails safe when no mode works.
- [ ] Think-time budget returns best-so-far with `budget_exhausted`; stale plans are rejected.
- [ ] Unknown policy (`strict`, `cautious`, `permissive`) works; critical unknowns fail safe.
- [ ] DecisionTrace includes every required field; every rejection has a specific reason.

### Learning and teaching

- [ ] One-shot teaching compiles a structured rule, tests positive and negative examples, and rejects invalid rules with line/column.
- [ ] One explanation of one bucket item classifies the cluster and a new instance.
- [ ] Concept revision preserves versions and handles disputes and contradictions.
- [ ] Discrepancies are appended to `discrepancies.jsonl` with episode and trace links; logging never changes behavior, and resolution is recorded only by human action.
- [ ] No autonomous learning loop exists; behavior changes only through human edits to domain code.

### Safety, persistence, and constraints

- [ ] Goal stack supports activation, satisfaction, failure, decomposition, and conflict resolution.
- [ ] Constraint precedence is enforced: every hard constraint filters before goals and soft constraints; the physical profile's category order is hard physical > hard contextual > hard personal.
- [ ] Fail-safe hook is called when no feasible action exists and its result is traced.
- [ ] Persistence round-trips all state; corruption is quarantined; safe mode works.
- [ ] Concurrency model is documented and the core is deterministic.
- [ ] No neural network weights, training code, embeddings, or LLM API calls exist anywhere.
- [ ] Reader plugin interface supports visual, audio, symbolic, numeric, structured, graph, and event readers without core edits.
- [ ] Requirements traceability (Section 25) is complete.

---

## 24. What We Are NOT Building

| Rejected idea                                  | What we do instead                                                                                                         |
| ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Neural networks                                | Classical transforms, geometry, and explicit object properties.                                                            |
| LLMs                                           | One structured human rule compiled into an AST interpreter.                                                                |
| Learned embeddings                             | Explicit signatures and named concepts.                                                                                    |
| End-to-end learned perception                  | Fourier/Hu/curvature shape features, trajectory primitives, finite-difference acceleration.                                |
| Opaque statistical models                      | Auditable counts and lookups attached to specific memories and predictions.                                                |
| Shared-memory hacks                            | Python objects copied into a Thought Copy.                                                                                 |
| "Resonance" as thought                         | Copy → project → validate → trace.                                                                                         |
| Learning from 10,000 examples                  | One human explanation plus explicit domain edits; discrepancies are logged for human review.                               |
| Domain-specific core                           | The same five blocks for chess, maze, tic-tac-toe, and vehicles.                                                           |
| Isolated action testing                        | Associative chaining + multi-agent projection + active remembering + context + abandonment.                                |
| Single-opponent assumption                     | Multi-agent world with many independent actors.                                                                            |
| Silent failure                                 | Structured trace + fail-safe hook.                                                                                         |
| Norvig-style generic search as the whole story | Objects, associative chains, and spatiotemporal projection first; bounded beam projection is a tool, not the architecture. |

---

## 25. Requirements Traceability

| Requirement                                                        | Where satisfied                    |
| ------------------------------------------------------------------ | ---------------------------------- |
| Generic, domain-independent thinking framework                     | Sections 1, 4, 4.1, 18             |
| Chess, maze, tic-tac-toe, AV as interchangeable reference profiles | Sections 4, 18, 22                 |
| Usable beyond physical, visual, and board-game domains             | Sections 4.1, 10.1, 11, 18.6, 23   |
| No neural networks, ever                                           | Sections 1.2, 2, 24; exit criteria |
| No LLMs, ever                                                      | Sections 1.2, 2, 24; exit criteria |
| Classical shape recognition                                        | Sections 5.2, 11.1                 |
| Classical movement recognition                                     | Sections 5.2, 11.2                 |
| Classical acceleration recognition                                 | Sections 5.2, 11.3                 |
| Objects accompany thoughts                                         | Sections 2, 16                     |
| Spatiotemporal reasoning                                           | Sections 15, 17                    |
| Domain physics before rules                                        | Sections 4.2, 16.1                 |
| Working memory                                                     | Section 8.1                        |
| Associative chaining                                               | Sections 8.2, 9.2                  |
| N-step multi-agent projection                                      | Sections 8.4, 8.5                  |
| Active remembering during projection                               | Sections 8.4, 8.5, 9.1–9.3         |
| Context injection                                                  | Sections 5.4, 8.6                  |
| Personal/contextual constraint override                            | Section 14                         |
| Plan abandonment (drive → tube)                                    | Sections 8.7, Example B            |
| Multi-agent world                                                  | Sections 2, 8.4, 8.5, 18           |
| One-shot human teaching                                            | Sections 9.5, 20F                  |
| Discrepancy log for human retraining                               | Section 9.7                        |
| Unknown Bucket                                                     | Section 9.4                        |
| Every decision explainable                                         | Section 8.13                       |
| Python implementation                                              | Sections 1.2, 21                   |
| Concept composition (circle → sphere → cylinder)                   | Section 12, 20D                    |
| Persistence                                                        | Section 9.8                        |
| Build sequence                                                     | Section 22                         |
| No code before approval                                            | Header, Section 27                 |

---

## 26. Gap Closure Ledger

### 26.1 The 45 gaps found in v1

| #   | Gap                                                      | Resolution                                                                    | Section          |
| --- | -------------------------------------------------------- | ----------------------------------------------------------------------------- | ---------------- |
| 1   | Signature extraction from raw input was unspecified      | Full classical pipelines for shape, movement, acceleration                    | 5.2, 11.1–11.3   |
| 2   | `state_hash` was undefined                               | Canonical JSON, quantized fields, SHA-256 prefix                              | 11.6             |
| 3   | Opponent policy model was undefined                      | AgentModel, pattern table, fallback, strategy shifts                          | 8.5, 9.3         |
| 4   | Fail-safe hook was undefined                             | Interface, inputs, outputs, defaults                                          | 19.5             |
| 5   | Composed-concept recognizer was circular                 | Base match + parameter grid + generated family distance                       | 12.3             |
| 6   | `actions_allowed` population/use was unspecified         | Populated from concept + domain + mode; used by candidate generation          | 16.3             |
| 7   | `relations` computation was unspecified                  | Derived each tick with explicit definitions                                   | 7.3              |
| 8   | `agent_id` assignment was unspecified                    | Tracker rules and id scheme                                                   | 7.2              |
| 9   | Intentions were missing from the object model            | Derived intentions with confidence and basis                                  | 8.5, 16.6        |
| 10  | Action `cost` was undefined                              | Cost formula, normalization, breakdown                                        | 10.4             |
| 11  | Unknown Bucket clustering algorithm was vague            | Deterministic leader clustering, merge, split                                 | 9.4              |
| 12  | Object Book search and multiple matches were unspecified | Matching algorithm, specificity, DISPUTED rule                                | 6.3              |
| 13  | Fail-safe behavior was undefined                         | Per-domain defaults and error behavior                                        | 18.4, 19.5       |
| 14  | UNKNOWN objects in projection were vague                 | Strict/cautious/permissive policy                                             | 8.11             |
| 15  | How goals are initially set was unspecified              | Domain config, human, context, engine decomposition                           | 13.2             |
| 16  | Goal–constraint relationship was undefined               | Hard filter, goal ranking, soft penalty                                       | 13.6, 14.3       |
| 17  | Goal conflict resolution was undefined                   | Priority, deadline, creation order, human escalation                          | 13.4             |
| 18  | `memory_links` maintenance was unspecified               | Append on episode store, LRU cap                                              | 16.4             |
| 19  | Object `constraints` maintenance was unspecified         | Recompute on creation/edit/mode change/load                                   | 16.5             |
| 20  | Version history format was undefined                     | Full-snapshot `VersionEntry`, rollback                                        | 6.4              |
| 21  | `source` semantics were undefined                        | Per-source status, revision, revalidation                                     | 6.2              |
| 22  | Associative Index build/query was undefined              | Key table, build, weighted query, activation                                  | 9.2              |
| 23  | SQLite vs JSONL was contradictory                        | JSON + JSONL chosen; no SQLite in v1                                          | 9.8              |
| 24  | Time synchronization was unspecified                     | Control cycle, snapshot age, plan age, defaults                               | 15.4–15.5        |
| 25  | Partially unknown scenes were unspecified                | Unknown fraction, critical unknown, policy                                    | 8.11             |
| 26  | Failed episodes in learning were unspecified             | Failures stored with outcome label; discrepancies logged for human retraining | 9.1, 9.7         |
| 27  | Concept validity duration was unspecified                | Revalidation schedule and retirement                                          | 6.2, 9.6         |
| 28  | `scale` in chess/tic-tac-toe was meaningless             | Domain primitive subsets; unsupported is an error                             | 10.5             |
| 29  | `attach`/`detach` semantics were undefined               | Attachment record and rigid-body behavior                                     | 10.2, 16.7       |
| 30  | `mode_switch` semantics were undefined                   | Mode graph, carried state, swapped state                                      | 10.2, 13.7, 18.3 |
| 31  | Salience weight tuning was unspecified                   | Domain config, human or deterministic calibration                             | 8.9              |
| 32  | Priority queue ordering was underspecified               | Salience, cost, action id                                                     | 7.4, 10.4        |
| 33  | Relation persistence was unspecified                     | Derived only; trace snapshots labeled derived                                 | 7.3, 16.2        |
| 34  | Candidate comparison function was undefined              | Lexicographic key with feasibility/violation/cost                             | 8.8              |
| 35  | Error handling was unspecified                           | Error hierarchy and per-error policy                                          | 9.9, 19.1–19.3   |
| 36  | Concurrency model was unspecified                        | Single-threaded core, immutable snapshots                                     | 19.4             |
| 37  | `Goal.mode` interaction was undefined                    | Mode ids, mode graph, goal set swap                                           | 13.7, 18.3       |
| 38  | Continuous vs discrete time fields conflicted            | TimeModel determines field meaning                                            | 15.2–15.3, 16.8  |
| 39  | Audio binding data structure was missing                 | AudioObject, AudioBinding, assignment algorithm                               | 5.5              |
| 40  | Unknown agent in projection was undefined                | Fallback motion model, `unknown_agent`, critical handling                     | 8.11             |
| 41  | "Five blocks" vs extra modules was contradictory         | Five conceptual blocks; support modules owned by blocks                       | 4                |
| 42  | SQLite contradiction                                     | Resolved by choosing JSON/JSONL                                               | 9.8              |
| 43  | `confidence` was overloaded                              | Recognition, feasibility, projection separated                                | 8.10, 16.1       |
| 44  | Time fields contradicted the time model                  | Discrete domains treat kinematics as optional/zero                            | 15.2, 16.8       |
| 45  | Primitives were not universal across domains             | Canonical vocabulary; domains declare subsets                                 | 10.5             |

### 26.2 Additional consistency fixes

| #   | Defect                                                             | Fix                                                               | Section |
| --- | ------------------------------------------------------------------ | ----------------------------------------------------------------- | ------- |
| 46  | Movement table said "32 points" but counted 32 values              | 16 points × `(x, y)` = 32 values                                  | 11.2    |
| 47  | Dangling "see Section 5.7" for audio                               | Audio binding now Section 5.5                                     | 5.5     |
| 48  | "Does not reason with statistics" conflicted with frequency counts | "No opaque statistical models"; counts are explicit evidence      | 2, 3    |
| 49  | "See Section 4" for composition was self-referential               | Composition is Section 12; concept record references it correctly | 6.1, 12 |
| 50  | `$1/Protractor` typo                                               | `$1`-recognizer / Protractor                                      | 5.2     |

### 26.3 Decisions made in this revision

These are defaults chosen to close the gaps. They are easy to change before coding; tell me if you want different values.

| Decision        | Chosen default                                         | Why                                                       |
| --------------- | ------------------------------------------------------ | --------------------------------------------------------- |
| Persistence     | JSON + JSONL, no SQLite                                | Dependency-free, human-readable, diffable, enough for v1. |
| Concurrency     | Single-threaded core                                   | Deterministic traces and simpler reasoning.               |
| Chess fail-safe | Flag/resign with reason                                | Never emit an illegal or silent move.                     |
| AV fail-safe    | Controlled stop + handover after 10 s                  | Safety-first.                                             |
| AV modes        | `drive`, `transit`, `walk`                             | Covers the drive → tube example.                          |
| Unknown policy  | Chess `strict`, AV `cautious`                          | Matches risk in each domain.                              |
| Projection      | Beam width 4; horizon chess 4, AV 5 s                  | Bounded, deterministic, explainable.                      |
| Audio plugin    | Interface and binding record now; implementation later | Reserves the hook without expanding v1.                   |

---

## 27. Review Checklist

Before any code is written, confirm:

1. [ ] Does the document now cover all 45 gaps in Section 26.1, with concrete algorithms rather than placeholders?
2. [ ] Are the consistency fixes in Section 26.2 correct?
3. [ ] Are the defaults in Section 26.3 acceptable, or do you want different values?
4. [ ] Is the five-block architecture still faithful to your vision: objects, associative chaining, multi-agent spatiotemporal projection, active remembering, context, constraints, abandonment?
5. [ ] Is the build sequence in Section 22 the order you want?
6. [ ] Is there any remaining requirement not covered by Section 25?
7. [ ] Is the core free of physical, visual, board-game, and single-opponent assumptions, so a new domain only supplies a reader and a DomainProfile?
8. [ ] Do you approve phase 1 (core object record + signatures + extraction + relations + tracking) to begin?

---

## 28. Inductive Generalisation (Block 5 extension)

### 28.1 Purpose

Inductive generalisation is a deterministic, attribute-based deduction
mechanism that lets ANYA propose generalised concepts from taught instances.
It is **not** neural learning: no embeddings, no gradients, no backpropagation,
no training data. The human always supplies the label and approves or corrects
ANYA's proposed generalisation before it becomes active.

### 28.2 Process

Given one or more taught positive instances (N objects observed over M steps):

1. **Structural alignment**: Map object roles across instances by shared
   supertype, attributes, and relation patterns (e.g. `ball` in instance 1
   aligns with `car` in instance 2 as `obj_1`).
2. **Multi-example Least General Generalisation (LGG)**: Compute the most
   specific description covering ALL positives. Keep attributes identical
   across all positives; drop anything that varies (generalised to "any").
3. **Negative refinement**: Check negatives against the generalised rule.
   Features present in negatives but not in the positive LGG become
   `must_not` constraints to exclude those negatives.
4. **Compile**: Emit an executable `recognizer_spec` AST predicate for runtime
   matching against new objects.

### 28.3 Concept layers

Every taught concept creates layered concepts in the Object Book:

| Layer | `layer_index` | `layer` | Source | Status |
|-------|--------------|---------|--------|--------|
| 0     | 0            | `human` | Human-written rule (specific objects) | `active` |
| 1     | 1            | `deduced` | ANYA's first generalisation (variables + supertypes) | `provisional` |
| 2+    | 2+           | `deduced` | ANYA's further generalisations (chained via `deduce_from()`) | `provisional` |

Each layer carries:
- `parent_concept` — the concept this layer derives from (None for layer 0)
- `concept_chain` — full lineage from human root
  (e.g. `["COLLISION", "COLLISION", "COLLISION"]`)
- `object_slots` — number of object variables bound
- `temporal_horizon` — projection steps the concept spans
- `generalized_from` — object IDs this was induced from (provenance)

Layer 0 uses the human-supplied label; layers created by `teach_instance()` and
`deduce_from()` are named `label::L{n}`.  Induction never overwrites an
existing human or induced concept: matching induced concepts are reused, and
otherwise a unique name is chosen (`label::L{n}` / `::2`).

### 28.4 Example

Human teaches: `ball hits wall → COLLISION` over steps [0,1,2], plus
`car hits barrier → COLLISION` over steps [0,1,2], plus negative
`bouncing ball hits wall → NOT COLLISION`.

ANYA deduces:

```
when obj_1 and obj_2 are objects
  and obj_1, obj_2 share supertype 'rigid_body'
  and obj_1.material.rigid == True
  and obj_1.affordances contains 'can_collide'
  and obj_2.material.rigid == True
  and obj_2.affordances contains 'can_block'
  and must_not:
    obj_1.material.bouncy != True
then concept = COLLISION
```

Layer 0 = human rule (`ball_1 hits wall_1 → COLLISION`), layer 1 = ANYA's
deduction (`obj_1 hits obj_2 → COLLISION`). Both are stored in the Object Book.

### 28.5 Constraints

- Human supplies the label; ANYA does not invent concept names.
- Human reviews and approves/rejects/corrects each proposed generalisation.
- No concept becomes `active` without human promotion (`book.promote()`).
- Deduction depth is capped (`max_layers`, default 3; `max_induction_layers`
  in `EngineConfig`).  `deduce_from()` raises `ValueError` when the next layer
  would exceed the cap; `induce_from_interaction()` returns
  `reason="layer_cap"` without creating a concept.
- Any induced concept with no executable rule (`human_rule` absent and
  `recognizer_spec` absent) is logged as an `unruled_concept` discrepancy
  (severity `info`) and is never acted upon; it remains `provisional` until a
  human supplies a rule and promotes it.
- Compiled recognisers enforce per-role supertype constraints, concrete
  material/affordance constraints, negative `must_not` constraints, all
  aligned relation targets, and — when the positives carry trajectory
  observations — a minimum trajectory length.
- ALL reasoning remains deterministic and explainable; every generalised rule
  traces back to explicit attributes on taught objects.

### 28.6 Runtime induction during agent interaction

When `EngineConfig.enable_inductive_generalisation` is `True` (default
`False`), the Thought Engine attempts inductive generalisation during
projection whenever two agents interact (ego + opponent).  This happens inside
`_project_candidate` and is bounded by:

- **`max_induction_layers`** (default 3, clamped to >= 0) — caps the deduction
  layer index (`layer_index <= max_induction_layers`; `0` disables runtime
  induction).
- **`induction_budget_ms`** (default `None`) — wall-clock time budget per
  decision for all inductions combined.

Repeated interactions are deduplicated within a decision cycle, and existing
human or induced concepts are never overwritten (matching induced concepts are
reused; otherwise a unique `::L{n}` / `::2` name is used).  Runtime-induced
concepts start at layer 1 (or `parent.layer_index + 1` when a parent is
supplied) with status `provisional`.

If an induced concept has no executable rule (no parseable `human_rule` and no
`recognizer_spec`), it is **logged as an `unruled_concept` discrepancy**
(severity `info`) but **not acted upon** — it stays `provisional` and never
becomes an active constraint.  Its discrepancy ID is recorded in
`DecisionTrace.discrepancy_ids` and `DecisionTrace.induction.discrepancy_ids`.
The engine never silently changes its behavior from an induced concept; a human
must review and promote it.

`evaluate_concept_chain()` recursively walks `parent_concept` and
`composition` links up to `max_layers` parent/composition hops (depth 0 is the
evaluated concept, so `max_layers=3` reaches from a layer-3 deduction to its
layer-0 human root; `max_layers=0` evaluates only the concept itself).  A
concept's own executable rule is primary; explicit composition (`AND`/`OR`)
constrains the match when present, and parent lineage contributes provenance
and fallback. Composition `parameters.role_map` maps base roles onto shared
bound objects (`{base_name: {base_role: bound_role}}`). An unruled root
concept evaluates to `False`; an unruled ancestor inside a chain is neutral
and does not contribute a match.

The `DecisionTrace` gains an `induction` summary field:
`enabled`, `inductions_done`, `max_layers`, `budget_ms`, `elapsed_ms`,
`budget_exhausted`, `records` (per-induction name, layer, status, chain,
objects, rule flag, discrepancy ID), and `discrepancy_ids`.

### 28.7 Bidirectional world ↔ deduction interaction & auto-composition (branch `deduction_world_interaction`)

Deductions live inside each Thought Copy via `WorldState.deductions` (isolated
by `copy_world()` so nothing leaks into the real world or sibling branches).
World snapshots persist and restore deductions through
`save_world()`/`load_world()`; `state_hash()` intentionally excludes deductions
because they are derived observations rather than state identity. Two optional
`DomainProfile` hooks (default no-ops) connect the spatiotemporal world and the
deductive layer:

- **`derive_relations(world) -> int`** — recomputes spatiotemporal relations
  (e.g. `approaches`, `blocks`, `hits`) from current positions, velocities,
  and geometry before concepts are evaluated.
- **`apply_deduction_effect(world, deduction) -> bool`** — applies an **active**
  (human-promoted) deduction's consequence back onto the Thought Copy (returns
  `True` when the world changed). `provisional` concepts are never passed here.

When `EngineConfig.enable_thought_deductions` is `True` (default `False`) and
a `book` is supplied to `ThoughtEngine`, `_run_thought_deduction_cycle()` runs
after every projection step in `_project_candidate()`:

1. **World → Deduction:** calls `profile.derive_relations(projected)`.
2. **Evaluate:** binds executable concepts in `self.book` — recognizer specs,
   human/teacher rule concepts, and compositions resolved via `role_map`,
   including passive objects — against object bindings using
   `evaluate_concept_chain()`. Only `active` and `provisional` concepts are
   evaluated (`disputed`/`retired` are skipped). Evaluation is bounded by
   `max_deduction_layers` (default 3) and `max_deduction_bindings` (default
   256 binding permutations per concept per pass; `0` means unlimited).
   Truncated binding enumeration emits a `deduction_binding_truncated` step
   event and increments `DecisionTrace.deductions.bindings_truncated`. For
   composition bases, missing, cyclic, or unruled bases evaluate to `False`
   (`AND` requires all bases; `OR` succeeds when any base matches), while an
   unruled parent lineage remains neutral and an unruled root is `False`.
3. **Synchronous Deduction → World:** at the end of each pass (so pass order
   never depends on concept name ordering), invokes
   `profile.apply_deduction_effect(projected, record)` **only for
   `status == "active"`** concepts. If the world changed, repeats up to
   `max_deduction_passes` (default 2) so chained deductions can fire.
4. **Trace:** each projected step advances `projected.step`/`timestamp` before
   running the cycle so `world.step` matches each record's `step` (1..N).
   Matches are recorded on `projected.deductions`,
   `step_record["deductions"]`, `Candidate.deductions`, and
   `DecisionTrace.deductions` (`enabled`, `max_passes`, `max_layers`,
   `max_bindings`, `bindings_truncated`, `deductions_count`, `effects_applied`,
   `records`, `auto_composed`). `include_provisional_deductions` (default
   `True`) controls whether `provisional` matches are recorded as read-only
   observations.

When `EngineConfig.enable_auto_composition` is `True` (default `False`),
`compose_concepts_from_matches()` inspects pairs of distinct non-composed,
non-retired concepts that matched in the same step and share at least one
object ID (skipping self-pairs and parent/child lineage pairs), unifies roles
deterministically into `obj_1`, `obj_2`, …, deduplicates by canonical
`(bases, role_map)`, and proposes a **`status="provisional"`** composed `AND`
concept (`proposed_by="auto_composition"`, bounded by `max_auto_compositions`,
default 8, and `max_slots=6`). During projection the engine calls the helper
with `add_to_book=False`: proposals are emitted only on
`DecisionTrace.deductions.auto_composed` (each with a serializable `definition`)
and are deduplicated across the decision, so projection never mutates the
shared `ObjectBook`. Direct callers retain the default `add_to_book=True`.
Auto-composed concepts never self-promote.

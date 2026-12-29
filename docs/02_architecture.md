> Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
> This program is free software: you can redistribute it and/or modify
> it under the terms of the GNU General Public License as published by
> the Free Software Foundation, either version 3 of the License, or
> (at your option) any later version.
# 02 — Architecture

This document tours ANYA's architecture block by block, with diagrams,
plain-language explanations, and references to the actual code. It assumes you
have read `01_introduction.md`.

**Domain maturity:** The example domains referenced throughout (chess, maze,
AV, tic-tac-toe) are **reference implementations** created to prove ANYA's
domain-neutrality. They are **not hardened production systems** — the core
engine blocks described here are the hardened component; each domain under
`domains/<name>/` is a proof-of-concept.

## Architecture at a glance

![ANYA architecture diagram — the five blocks and their data flow](anya_architecture.png)

*The five blocks — Object Reader, Object Book, Thought Copy, Thought Engine, and Memory & One-Shot Teaching — and their data flow.*

## The big picture: end-to-end decision cycle

ANYA's decision cycle works like this:

```
raw input
   │
   ▼
┌─────────────────┐
│ Block 1: Reader │  turns raw input (FEN, maze grid, contours,
│ PerceptionPlugin│  terrain contour) into Object records
└─────────┬───────┘
          │ Object records
          ▼
┌─────────────────┐
│ Block 2: Object │  matches objects against concepts (MATCH /
│      Book       │  UNKNOWN / DISPUTED); unknowns → bucket
└─────────┬───────┘
          │ recognized objects
          ▼
┌─────────────────┐
│ Block 4: Thought│  the decision loop: admit to working memory,
│     Engine      │  generate candidates, project on Thought Copies,
│                 │  evaluate constraints/costs, select best
└─────────┬───────┘
          │ candidates projected here
          ▼ (private scratch copies)
┌─────────────────┐
│ Block 3: Thought│  deep-copies of the world; conflict resolver
│     Copy        │  checks projected actions against world state
└─────────┬───────┘
          │ constraints & costs evaluated
          ▼
┌─────────────────┐
│ best candidate  │  selected → DecisionTrace + Episode stored
│   chosen        │  in memory; fail-safe if nothing feasible
└─────────┬───────┘
          │
          ▼
┌─────────────────┐
│ Block 5: Memory │  remembers episodes, clusters unknowns, accepts
│    & Teaching   │  one-shot human rules, proposes deterministic inductions
│                 │  (core/generalize.py extension), persists everything
└─────────────────┘
```

Every domain plugs in through a single extension point: the `DomainProfile`
(Section 4.1 of ANYA Foundation). The core never imports a domain module.

---

## Block 1 — Reader: turning raw input into objects

### Purpose

Convert whatever the domain receives (a FEN string, a 2D maze array, camera
contours, a terrain contour) into `Object` records. The reader never mutates the
world or the book — it only produces objects.

### Data flow: raw input → Object records

```
┌─────────────────┐     ┌─────────────────────────────────────┐
│   Raw input     │     │  PerceptionPlugin.read(raw_input,   │
│  (FEN string,   │────▶│   context) → PerceptionResult       │
│  maze grid,     │     │                                       │
│  contours,      │     │  PerceptionResult {                 │
│  terrain}       │     │    frame_id, timestamp,             │
└─────────────────┘     │    objects: [Object, Object, ...],  │
                        │    degraded: bool,                  │
                        │    errors: [str, ...]               │
                        │  }                                  │
                        └─────────────────────────────────────┘
```

The reader is **stateless and side-effect free**: it does not touch
`WorldState`, `ObjectBook`, or `MemorySystem`. It only inspects raw input and
emits new `Object` records.

---

### `core/object.py` — `Object` record (field-by-field)

`Object` is the universal record for every entity ANYA knows about. Every
reader produces `Object` records; every block reads or writes fields on them.

```python
@dataclass
class Object:
    # --- Identity ---
    id: str                          # Unique object ID (max 256 chars)
    class_name: str = "UNKNOWN"      # e.g. "white_pawn", "wall", "vehicle"
    class_type: str = "object"       # object | agent | context_fact | hazard

    # --- Domain payload ---
    domain_state: dict = field(default_factory=dict)
    # Domain-specific fields: symbol, color, square, speed, position, etc.
    # Capped at MAX_DOMAIN_STATE_KEYS = 4096 entries.

    # --- Tracking / re-identification ---
    previous_id: str | None = None   # Prior ID if object was re-identified
    agent_id: str | None = None      # Which agent controls this object

    # --- Signatures (Block 1 recognition) ---
    signature: dict[str, list[float] | None] = field(default_factory=dict)
    # Named visual channels: "shape", "movement", "acceleration"
    # Capped at MAX_SIGNATURE_CHANNELS_PER_OBJECT = 256
    signature_valid: dict[str, bool] = field(default_factory=dict)
    # Validity mask: which channels have usable data

    # --- Space / kinematics / material ---
    space: dict[str, Any] | None = None       # e.g. {"position": [x, y]}
    kinematics: dict[str, Any] | None = None  # e.g. {"velocity": [vx, vy]}
    material: dict[str, Any] | None = None

    # --- Derived / computed ---
    relations: dict[str, Any] = field(default_factory=dict)
    # Filled by derive_relations (Block 3). Capped at MAX_RELATIONS_PER_OBJECT = 4096.
    actions_allowed: list[str] = field(default_factory=list)
    # Actions this object may take. Capped at MAX_ACTIONS_ALLOWED = 256.
    salience: float = 0.0                  # Importance for working-memory admission
    recognition_confidence: float = 1.0    # Confidence from recognition (0.0-1.0)
    state: str = "KNOWN"                   # KNOWN | UNKNOWN | DISPUTED | LOST

    intentions: list[dict] = field(default_factory=list)
    # Predicted intentions. Capped at MAX_INTENTIONS_PER_OBJECT = 256.
    memory_links: list[str] = field(default_factory=list)
    # Links to memory episodes. Capped at MAX_MEMORY_LINKS = 4096.
    constraints: list[str] = field(default_factory=list)
    # Constraint IDs applying to this object. Capped at MAX_CONSTRAINTS_PER_OBJECT = 256.
    attachments: list[str] = field(default_factory=list)
    # Attachment IDs. Capped at MAX_ATTACHMENTS_PER_OBJECT = 256.
    metadata: dict[str, Any] = field(default_factory=dict)
    # Extra key/value data. Capped at MAX_METADATA_KEYS = 4096.
    last_accessed: float = 0.0             # Timestamp of last working-memory access

    # --- Hardening fields (real-world / physical domains) ---
    semantic_class: str | None = None      # e.g. "pedestrian", "vehicle", "obstacle"
    affordances: list[str] = field(default_factory=list)  # e.g. "can_move", "can_collide"
    # Capped at MAX_AFFORDANCES_PER_OBJECT = 64
    threat_level: float = 0.0              # 0.0 harmless … 1.0 critical (clamped to [0,1])
    predictability: float = 1.0            # 1.0 predictable … 0.0 erratic (clamped to [0,1])

    # --- Spatiotemporal generalisation (Block 5 extension) ---
    supertype: str | None = None           # Shared abstract type, e.g. "rigid_body"
    trajectory: list[dict] = field(default_factory=list)
    # Time-ordered (t, space, kinematics) snapshots, capped at 1024 points
```

#### `__post_init__` hardening

- Empty `id` → `"unnamed_object"`
- `id` truncated to `MAX_OBJECT_ID_LENGTH = 256`
- All mapping/dict fields truncated to their max entry counts
- All list fields truncated to their max entry counts
- `threat_level` clamped to `[0.0, 1.0]`
- `predictability` clamped to `[0.0, 1.0]`
- `trajectory` truncated to `MAX_TRAJECTORY_POINTS = 1024`
- `supertype` truncated to `MAX_SUPERTYPE_LENGTH = 128`

---

### `core/reader.py` — Perception plugin contract

```python
@dataclass
class PerceptionResult:
    frame_id: str                         # Identifier for this frame/read
    timestamp: float                      # Wall-clock time of the read
    objects: list[Object]                 # Produced object records
    degraded: bool = False                # True if read was partial/noisy
    errors: list[str] = field(default_factory=list)  # Human-readable error messages
```

```python
class PerceptionPlugin(ABC):
    name: str                             # Plugin identifier (unique per domain)
    version: str                          # Version string (e.g. "1.0")
    modalities: list[str]                 # Input types it accepts (e.g. ["fen", "array"])
    supported_domains: list[str]          # Domains this plugin serves (e.g. ["chess"])

    @abstractmethod
    def read(self, raw_input: Any, context: dict[str, Any]) -> PerceptionResult:
        """Convert raw input into new objects without mutating world or book."""
```

#### ReaderRegistry lifecycle

```python
class ReaderRegistry:
    REQUIRED_ATTRIBUTES = ("name", "version", "modalities", "supported_domains")

    def __init__(self) -> None
    def register(self, plugin: PerceptionPlugin) -> None
    def select(self, domain: str, modality: str | None = None) -> PerceptionPlugin | None
    def read(self, raw_input, context, ...) -> PerceptionResult
    def _record_failure(self, plugin_name: str, message: str) -> None
```

1. **Registration** — `register(plugin)` validates that the plugin has all four
   required attributes. Missing attributes raise `PluginError`.
2. **Selection** — `select(domain, modality)` finds a plugin matching the
   domain and optional modality. Returns `None` if no match.
3. **Reading** — `read()` delegates to the selected plugin's `read()` method,
   wraps the result in a `PerceptionResult`, and counts failures.
4. **Failure tracking** — Each degraded/failed frame increments a consecutive
   failure counter. After **3 consecutive failures**, `FailSafeRequired`
   (Section 9.9) is raised and the plugin is disabled for the session.

**Hardening bounds:** `MAX_FAILURE_LOG = 10000`, `MAX_PLUGINS = 256`.

---

### `core/signature.py` — Classical signature extraction

Extracts visual channels from contours (2D closed curves) and trajectories
(time-stamped (t, x, y) points). All processing is classical signal processing
— no neural networks, no embeddings, no learned features.

#### Channel table

| Channel | Length | Source | What it captures |
|---------|--------|--------|------------------|
| `shape` | 41 values | Closed contour | Fourier descriptors (16), Hu moments (7), curvature histogram (16), aspect ratio (1), fill ratio (1) |
| `movement` | 52 values | Trajectory | Normalized path (32), velocity profile (8), curvature profile (8), endpoint cosines (4) |
| `acceleration` | 20 values | Trajectory | Binned acceleration means |

#### Shape channel (41 values) — `extract_shape_signature(contour)`

1. **Resample** the contour to 128 uniformly spaced points (closed polyline).
2. **Normalize** translation (subtract centroid) and scale (divide by RMS radius).
3. **Fourier descriptors** (16 values): For harmonics 1-16, compute the magnitude
   of the discrete Fourier transform of the normalized contour. Normalize by |Z₁|
   (the first harmonic) to achieve scale invariance.
4. **Hu moments** (7 values): Classical rotation/scale/translation-invariant
   moment invariants from the normalized contour.
5. **Curvature histogram** (16 values): Bin the turning angle at each vertex
   into 16 bins over [-π, π].
6. **Aspect ratio** (1 value): Width/height of the PCA-aligned bounding box.
7. **Fill ratio** (1 value): Contour area / convex hull area.
8. **Clip** all values to [0, 1].

Total: 16 + 7 + 16 + 1 + 1 = **41 values**.

#### Movement channel (52 values) — `extract_movement_signature(trajectory)`

1. **Parse** the trajectory into (t, x, y) triples.
2. **Smooth** with a Savitzky-Golay filter (window 5).
3. **Resample** to 16 uniformly spaced points along arc length.
4. **Normalize** rotation: align the net displacement vector with the x-axis.
5. **Trajectory values** (32): 16 points × (x, y) coordinates, each clipped to [0, 1].
6. **Velocity profile** (8): Speed in each of 8 equal time segments, normalized by max speed.
7. **Curvature profile** (8): Absolute heading change in each of 8 arc-length segments, normalized.
8. **Endpoints** (4): cos/sin of first and last heading angles.

Total: 32 + 8 + 8 + 4 = **52 values**.

#### Acceleration channel (20 values) — `extract_acceleration_signature(trajectory)`

1. Compute finite differences of velocity over time.
2. Bin into 20 equal time segments, taking the mean acceleration magnitude per bin.
3. Normalize by max acceleration.

Total: **20 values**.

#### `build_visual_signature`

```python
def build_visual_signature(
    contour=None, trajectory=None
) -> tuple[dict[str, list[float] | None], dict[str, bool]]
```

Returns `(signature_dict, validity_dict)`:
- `signature = {"shape": [...41 floats...] or None, "movement": [...52 floats...] or None, "acceleration": [...20 floats...] or None}`
- `validity = {"shape": bool, "movement": bool, "acceleration": bool}`

A channel is valid only if its source data was provided and extraction succeeded.

#### Hashing — `state_hash` / `action_hash`

```python
def state_hash(world, profile=None) -> str
def action_hash(...) -> str
```

Content-addressed hashes produced by canonicalizing world state and action
data via `canonicalize_value` (which sorts dict keys, normalizes floats, etc.),
then serializing to JSON and computing a SHA-256 hash. Used for snapshot
identity, cache keys, and change detection. Derived/volatile data is excluded
from `state_hash()`, including `WorldState.deductions` and other deduction
observations.

---

### `core/tracking.py` — Object tracking across frames

```python
class Track:
    track_id: str                       # e.g. "track_0001"
    object_id: str                      # Linked object ID (e.g. "obj_0042")
    last_position: tuple | None         # Last known (x, y) position
    last_velocity: tuple | None         # Last known (vx, vy) velocity
    last_state: dict                    # Last domain_state snapshot
    lost: bool                          # True if track is currently lost
    missed_frames: int                  # Consecutive frames without detection
    last_seen: float                    # Timestamp of last successful match
```

```python
class Tracker:
    def __init__(self,
                 max_missed_frames: int = 5,
                 position_gate: float = 1.0,
                 velocity_gate: float | None = None,
                 association_metric: Callable | None = None)
```

#### Tracking algorithm

1. **For each detection** (new `Object` from the reader):
   a. Compute association cost against every existing track using position
      distance (gated by `position_gate`) and optionally velocity distance
      (gated by `velocity_gate`).
   b. If a custom `association_metric` is provided, use it instead.
   c. Assign the detection to the track with the lowest cost (greedy matching,
      one-to-one).
   d. Unassigned detections → create new tracks with new object IDs (`obj_0001`,
      `obj_0002`, ...) and agent IDs (`agent_1`, `agent_2`, ...).
2. **For unmatched existing tracks**: increment `missed_frames`. If it exceeds
   `max_missed_frames`, mark the track as `lost`.
3. **Re-acquisition**: A lost track can be re-acquired by a new detection if
   the signature matches and position is within `position_gate`. Unlike initial
   matching, re-acquisition does NOT require full `domain_state` equality
   (position is allowed to change).
4. **Eviction**: When total tracks exceed `MAX_TRACKS`, evict lost tracks first
   (oldest `last_seen`), then active tracks.

**Hardening bound:** `MAX_TRACKS` caps total concurrent tracks.

---

### Complete example: chess reader

A chess reader reads a FEN string like
`rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1` and emits one
`Object` per piece:

| Object ID | class_name | domain_state |
|-----------|-----------|--------------|
| `wp_a2` | `white_pawn` | `{"symbol": "P", "color": "white", "square": "a2", "piece_type": "pawn", "has_moved": false}` |
| `wr_a1` | `white_rook` | `{"symbol": "R", "color": "white", "square": "a1", ...}` |
| `bk_e8` | `black_king` | `{"symbol": "k", "color": "black", "square": "e8", ...}` |

Each object has `recognition_confidence = 1.0`, `state = "KNOWN"`,
`actions_allowed = ["move"]`. No signatures are needed for chess (symbolic
recognition is sufficient).

The reader produces objects only. Recognition (matching `class_name` to
concepts) happens in Block 2.

---

## Block 2 — Object Book: recognizing objects

### Purpose

Match each perceived `Object` against named `Concept` records and decide what
it is. The Object Book returns one of three statuses: `MATCH`, `UNKNOWN`, or
`DISPUTED`. Objects that match nothing go into the Unknown Bucket (Block 5)
for later teaching.

### Data flow: Object → Concept match

```
┌─────────────┐     ┌─────────────────────────────────────────────────────┐
│   Object    │     │  ObjectBook.classify(obj)                           │
│  (from      │────▶│                                                     │
│   reader)   │     │  1. Filter: active/provisional, not expired         │
│             │     │  2. Score: combined_confidence(obj, concept)        │
│             │     │     - Symbolic path (class_name match → 1.0)        │
│             │     │     - Signature path (weighted-L2 over channels)    │
│             │     │     - Predicate path (human_rule / recognizer_spec) │
│             │     │     - Behavioral fallback (affordances match)       │
│             │     │  3. Filter: confidence >= min_confidence            │
│             │     │  4. Sort: confidence desc, specificity desc, name   │
│             │     │  5. Decide:                                         │
│             │     │     - None → UNKNOWN                                │
│             │     │     - Top two within 0.05 → DISPUTED                │
│             │     │     - Else → MATCH (top concept)                    │
│             │     │                                                     │
│             │     │  MatchResult {                                      │
│             │     │    status: MATCH \| UNKNOWN \| DISPUTED             │
│             │     │    concept: Concept \| None                         │
│             │     │    confidence: float                                │
│             │     │    alternatives: [(name, conf), ...]                │
│             │     │  }                                                  │
└─────────────┘     └─────────────────────────────────────────────────────┘
```

---

### `core/book.py` — `Concept` record (field-by-field)

```python
@dataclass
class Concept:
    # --- Identity ---
    name: str                          # Concept name (e.g. "white_pawn", "mountain")
    version: int = 1                   # Version number, incremented on each change
    status: str = "active"             # active | provisional | disputed | retired
    source: str = "human_taught"       # human_taught | composed
    class_type: str = "object"         # object | agent | context_fact | hazard

    # --- Signature matching ---
    signature_templates: dict = field(default_factory=dict)
    # Channel name → template vector (e.g. {"shape": [41 floats]})
    signature_valid: dict = field(default_factory=dict)
    # Channel name → whether template is valid
    signature_weights: dict = field(default_factory=dict)
    # Channel name → weight for combined confidence
    distance_threshold: float = 0.3    # Max weighted-L2 distance for a match
    min_confidence: float = 0.5        # Minimum confidence to consider a match

    # --- Properties and rules ---
    properties: dict = field(default_factory=dict)
    # Key/value properties (e.g. {"symbol": "P", "color": "white", "value": 100})
    allowed_actions: list = field(default_factory=list)
    # Actions this concept permits (e.g. ["move"])
    human_rule: str | None = None      # Structured rule text (Section 9.5)
    recognizer_spec: dict | None = None  # JSON AST spec for machine recognition

    # --- Behavioral fallback (open-set recognition) ---
    behavioral_signature: dict = field(default_factory=dict)
    # Template for behavior-based matching (e.g. {"speed": 5.0})
    behavioral_weight: float = 0.0     # How much to trust behavior (0.0-1.0)
    affordance_match: list = field(default_factory=list)
    # Required affordances (e.g. ["can_move"])

    # --- Lifecycle ---
    valid_until: float | None = None   # Expiration timestamp; None = never expires
    match_count: int = 0               # Diagnostics: how many times matched
    dispute_count: int = 0             # Diagnostics: how many times disputed
    rejection_count: int = 0           # Diagnostics: how many times rejected
    version_history: list = field(default_factory=list)
    # Full snapshots from record_version()
    created_at: float = 0.0            # Creation timestamp
    updated_at: float = 0.0            # Last update timestamp
    inherited_properties: dict = field(default_factory=list)
    # Properties inherited from a base concept
    overrides: list = field(default_factory=list)
    # Property names overridden from base
    composition: dict | None = None    # Composition spec (Section 12)
    generator_spec: dict | None = None # Generator spec (Section 12)

    # --- Inductive generalisation fields (Block 5 extension) ---
    supertype: str | None = None
    subtypes: list[str] = field(default_factory=list)
    object_slots: int = 1              # Bound object variables (obj_1, obj_2, ...)
    temporal_horizon: int = 1          # Steps spanned (1 = static)
    generalized_from: list[str] = field(default_factory=list)
    proposed_by: str = "human"         # "human" | "induction" | "composition"
    layer_index: int = 0               # 0 = human root, 1+ = deduced layers
    parent_concept: str | None = None
    concept_chain: list[str] = field(default_factory=list)
    layer: str = "human"               # "human" | "deduced" | "composed"
```

#### Concept lifecycle states

```
┌─────────┐
│ active  │────────┐
└────┬────┘        │
     │ retires      ▼
     │          ┌─────────┐
     │          │ retired │
     └──────────▶ └─────────┘
                ▲
                │ promotes
        ┌───────┴───────┐
        ▼               │
    ┌─────────┐         │
    │         │<────────┘
    │         │ disputes
    │ disputed│────────┐
    │         │         │
    └─────────┘         │
         ▲               │
         │ creates       │
    ┌────┴────┐          │
    │         │          │
    │provisional│         │
    │         │          │
    └─────────┘          │
                         │
    ┌────────────────────┘
    │
    ▼
┌─────────────┐
│  teachable  │  (compiled via compile_rule → active)
└─────────────┘
```

### `core/book.py` — `MatchResult` record

```python
@dataclass
class MatchResult:
    status: str          # MATCH | UNKNOWN | DISPUTED
    concept: Concept | None = None   # Matched concept (None if UNKNOWN/DISPUTED)
    confidence: float = 0.0          # Confidence score (0.0-1.0)
    alternatives: list[tuple[str, float]] = field(default_factory=list)
    # Runner-up concepts [(name, confidence), ...]
    candidates: list[tuple[str, float]] = field(default_factory=list)
    # All candidates within 0.05 of top (for DISPUTED)
    provisional: bool = False        # True if matched concept is provisional
```

### `core/book.py` — `ObjectBook` class

```python
class ObjectBook:
    def __init__(self, concepts: list[Concept] | None = None)
    def add(self, concept: Concept) -> None
    def active_concepts(self) -> list[Concept]
    def classify(self, obj: Object) -> MatchResult
```

#### `classify` algorithm (Section 6.3) — step by step

**Step 1 — Filter concepts**

Skip any concept where:
- `status` is not `"active"` or `"provisional"`, OR
- `is_expired(now)` is True (`valid_until` is set and current time exceeds it)

**Step 2 — Compute combined confidence for each concept**

For each remaining concept, compute `combined_confidence(obj, concept)`:

**Path A — Symbolic path** (exact token match):
- If `obj.class_name == concept.name`: confidence = 1.0
- Otherwise: continue to next path

**Path B — Signature path** (vector similarity):
- If concept has `signature_templates` with at least one valid channel:
  - Compute weighted-L2 combined confidence between `obj.signature` and
    `concept.signature_templates`
  - If no signature channel is valid on either side: confidence = 0.0
- If concept also has a predicate rule (`human_rule` or `recognizer_spec`):
  - Evaluate the rule via `_rule_matches(obj, concept)`
  - If rule fails: confidence = 0.0

**Path C — Predicate path** (rule-only concepts):
- If concept has `human_rule` or `recognizer_spec` but no signature templates:
  - Evaluate the rule; if it fails: confidence = 0.0; if passes: confidence = 1.0

**Path D — Behavioral fallback** (open-set recognition):
- If nothing else matched but concept has `behavioral_signature` or
  `affordance_match`:
  - Check that object has all required affordances
  - Compute overlap score between object behavior and concept template
  - confidence = overlap × behavioral_weight (0.0-1.0)

**Step 3 — Filter by min_confidence**

Keep only candidates with `confidence >= concept.min_confidence`.

**Step 4 — Sort deterministically**

Sort by:
1. `confidence` descending
2. `specificity` descending (number of properties + valid signature channels + rule presence)
3. `concept.name` ascending

**Step 5 — Decide status**

- No candidates → `UNKNOWN`
- Top two candidates within 0.05 confidence → `DISPUTED` (both record a dispute)
- Otherwise → `MATCH` (top concept records a match)

#### `record_version` / `restore` / `promote` / `demote` / `retire`

- `record_version(concept_name, change_type, summary, ...)` — Snapshot the
  current concept, increment its version, append to `version_history`.
- `restore(concept_name, ...)` — Revert to a previous snapshot.
- `promote(concept_name)` — Change `provisional` → `active`, record version.
- `demote(concept_name)` — Return a promoted concept to `provisional`, record
  version (`change_type="demote"`).
- `retire(concept_name)` — Change status → `retired`, record version.

Retired concepts are skipped by `active_concepts()` and `classify()`.

---

### Complete example: chess Object Book

```python
from core.book import ObjectBook, Concept

concepts = []
for name, data in CHESS_PIECES.items():
    concepts.append(Concept(
        name=name,                           # "white_pawn", "black_king", etc.
        version=1,
        status="active",
        source="human_taught",
        class_type="object",
        signature_templates={},              # No signatures needed for chess
        signature_valid={},
        signature_weights={},
        distance_threshold=0.3,
        min_confidence=0.5,
        properties={                         # Symbolic properties
            "symbol": data["symbol"],        # "P", "K", etc.
            "color": data["color"],          # "white", "black"
            "value": data["value"],          # 100, 0, etc.
        },
        allowed_actions=["move"],
        human_rule=None,
        recognizer_spec=None,
    ))
book = ObjectBook(concepts)

# Recognition:
obj = Object(id="wp_a2", class_name="white_pawn",
             domain_state={"symbol": "P", "color": "white", "square": "a2"})
result = book.classify(obj)
# result.status == "MATCH"          (symbolic path, class_name matches)
# result.concept.name == "white_pawn"
# result.confidence == 1.0
```

---

### Complete example: terrain "mountain" concept (one-shot teaching)

```python
from core.book import ObjectBook, Concept
from core.teacher import compile_rule

book = ObjectBook()  # Empty book — everything starts as UNKNOWN

# Human teaches "mountain" via compile_rule (Section 9.5):
rule_text = """concept mountain:
  when has_property(terrain_type, mountain)
  properties symbol: mountain, terrain_type: mountain
  actions []
  threshold 0.3
"""

concept = compile_rule(
    rule_text, book=book,
    positive_example=mountain_object,
    negative_examples=[hill_object, plain_object, sea_object],
    bucket=memory.bucket,
    cluster_id=mountain_cluster_id,
    memory=memory,
)
book.add(concept)

# Now classification works:
result = book.classify(new_mountain_object)
# result.status == "MATCH"
# result.concept.name == "mountain"
# result.confidence >= 0.5

result = book.classify(hill_object)
# result.status == "UNKNOWN"        (hill signature is far from mountain template)
```

---

## Block 3 — Thought Copy: thinking without touching reality

### Purpose

Deep-copy the world so candidate actions can be projected ahead without
mutating the real state. Also hosts the conflict resolver, which detects
conflicts between projected actions and world state.

### Data flow: Thought Copy cycle

```
┌─────────────────────┐     ┌─────────────────────────────────────────────┐
│   Real WorldState   │     │  copy_world(world)                          │
│  (never mutated)    │────▶│  → Thought Copy (private scratch)           │
│                     │     │                                               │
│  objects: {...}     │     │  ┌─────────────────────────────────────┐    │
│  context: {...}     │     │  │  apply_candidate(copy, candidate)   │    │
│  goals: [...]       │     │  │  → mutates copy only                │    │
└─────────────────────┘     │  │                                       │    │
                            │  │  [optional: project N steps ahead]    │    │
                            │  │                                       │    │
                            │  │  evaluate_constraints(copy, cand)     │    │
                            │  │  → {feasible, violations, cost}       │    │
                            │  └─────────────────────────────────────┘    │
                            │                                             │
                            │  Discard copy. Real world untouched.          │
                            └─────────────────────────────────────────────┘
```

---

### `core/copy.py` — `WorldState` record (field-by-field)

```python
@dataclass
class WorldState:
    # --- Identity ---
    world_id: str                        # Unique world ID (e.g. "chess_0")
    parent_world_id: str | None = None   # ID of the world this was copied from

    # --- Time ---
    step: int                            # Step number within the domain
    time_step: float                     # Duration of one step (seconds)
    timestamp: float = 0.0               # Wall-clock timestamp
    time_model: str                      # "discrete" | "continuous" | "event"

    # --- Domain ---
    domain: str                          # Domain name (e.g. "chess", "maze")
    mode: str                            # Current mode (e.g. "normal", "explore")

    # --- Contents ---
    objects: dict[str, Any]              # Object records keyed by object ID
    agents: dict = field(default_factory=dict)
    # Agent records keyed by agent ID
    context: dict = field(default_factory=dict)
    # Domain-specific context (FEN, maze array, agent_pos, etc.)
    goals: list = field(default_factory=list)
    # Active Goal records
    constraints: list = field(default_factory=list)
    # Active Constraint records
    attachments: dict = field(default_factory=dict)
    # Attachments keyed by attachment ID
```

#### `copy_world` algorithm

```python
def copy_world(world, new_world_id=None) -> WorldState
```

1. `copied = copy.deepcopy(world)` — Independent deep copy of every field.
2. `copied.parent_world_id = world.world_id` — Record lineage.
3. `copied.world_id = new_world_id or f"{world.world_id}_copy"` — New identity.
4. Return `copied`.

**Key guarantee:** The original `world` is never mutated. All projection
happens exclusively on Thought Copies.

---

### `core/copy.py` — Conflict resolver

```python
@dataclass
class ConflictEvent:
    rule: str                            # Name of the violated rule
    reason: str                          # Human-readable reason
    objects: list[str]                   # Object IDs involved
    values: dict[str, Any]               # The conflicting values
    severity: str                        # "hard" | "soft"
    projected_world_id: str | None = None

@dataclass
class ConflictResolution:
    feasible: bool                       # False if any hard conflict found
    conflicts: list[ConflictEvent]       # All detected conflicts
    confidence_penalty: float = 0.0      # Penalty for soft conflicts
```

```python
class ConflictResolver:
    def __init__(self) -> None
    def register_rule(self, name: str, predicate: Any) -> None
    #   predicate: (world, candidate_a, candidate_b) -> bool
    def register_handler(self, name: str, handler: Any) -> None
    def resolve(self, world: WorldState, candidate: dict[str, Any],
                agent_id: str | None = None) -> ConflictResolution
```

#### Conflict resolution algorithm

1. For each registered conflict rule `name`:
   a. Call `predicate(world, candidate_a, candidate_b)` where `candidate_a`
      is the candidate being evaluated and `candidate_b` is any other
      candidate or world state object.
   b. If `True`, record a `ConflictEvent` with the rule name, reason,
      involved objects, and values.
2. If any conflict has `severity == "hard"`: `feasible = False`.
3. Sum confidence penalties from all soft conflicts.
4. Return `ConflictResolution`.

**Domain-neutral:** The core contains no built-in conflict rules. Each domain
registers its own predicates via `DomainProfile.conflict_rules`, which the
engine automatically registers in `ThoughtEngine.__init__`.

**Hardening bounds:** `MAX_CONFLICT_RULES = 4096`, `MAX_CONFLICT_EVENTS = 1024`,
`MAX_OBJECTS_PER_WORLD = 100000`.

---

### `core/relations.py` — Derived relations

```python
def derive_relations(world: WorldState,
                     profile: DomainProfile | None = None
                     ) -> dict[str, dict[str, list[str]]]
```

Computes derived relations between all pairs of objects and writes them into
each object's `relations` field.

**Algorithm:**
1. Sort all objects by ID (deterministic ordering).
2. For each relation name in the vocabulary (built-in `CORE_RELATIONS` plus
   profile-extended `relation_vocabulary`):
   a. For each object `a`, find all objects `b` where `predicate(world, a, b)`
      is True.
   b. Sort target IDs deterministically.
   c. Cap targets at `MAX_RELATION_TARGETS` per relation per object.
3. Write `{object_id: {relation_name: [target_id, ...]}}` into each object's
   `relations` field.
4. Return the full relations dict.

**Built-in relations** (from `CORE_RELATIONS`): `same_agent`, `attached_to`,
and others. Profile predicates in `relation_vocabulary` extend or override.

---

### Kinematic projection

```python
def project_kinematics(obj: Object, dt: float,
                       velocity_key: str = "velocity",
                       position_key: str = "position"
                       ) -> dict[str, float] | None
```

Projects an object's kinematic state forward by `dt` seconds:
`position += velocity × dt`. Returns the new position dict or `None` if the
object has no kinematics/space data.

```python
def apply_kinematic_projection(world: WorldState, dt: float) -> None
```

Applies kinematic projection to every object in `world` that has velocity and
position data, mutating their `space` and `domain_state` in place. Used to
project time forward on a Thought Copy without generating explicit action
candidates.

---

### Complete Thought Copy example: chess move projection

```
Real world:  white king on e1, black queen on d8, white to move

Candidate:  e1-e2 (king moves forward)

Thought Copy 1 (my move):
  └─ Apply e1-e2: white king now on e2
  └─ Check: is e2 attacked by black queen? No → king safe
  └─ Constraint c_king_safety: satisfied (hard)
  └─ Constraint c_material: no capture, neutral cost

Thought Copy 2 (opponent reply, horizon=2):
  └─ Predict black's reply: Qd8-e7 (from memory pattern)
  └─ Apply Qd8-e7: black queen now on e7
  └─ Check: is e2 attacked by black queen on e7? No → still safe
  └─ Constraint c_king_safety: satisfied (hard)

Result: candidate e1-e2 is feasible, cost = 0.15 (low material change)
```

The real board is never touched during any of this projection.

---

## Block 4 — Thought Engine: the decision loop

### Purpose

Given a `WorldState` and a `DomainProfile`, decide what action to take and
produce a fully explainable `DecisionTrace`. The engine is the core of ANYA's
spatiotemporal reasoning: it simulates candidate actions on Thought Copies,
evaluates constraints and costs, and ranks candidates deterministically.

---

### Data flow: complete decision cycle

```
┌─────────────────────────────────────────────────────────────────────────┐
│  ThoughtEngine.decide(world, profile, trace_id, context_facts)          │
│                                                                         │
│  Step 1: Context facts                                                  │
│    world ──▶ _apply_context_facts() ──▶ thought_world (Thought Copy)   │
│                                                                         │
│  Step 2: Working memory admission                                       │
│    thought_world.objects ──▶ _admit_objects() ──▶ working_memory       │
│    (capacity 7, ego + goal objects pinned)                              │
│                                                                         │
│  Step 3: Candidate generation                                           │
│    working_memory ──▶ profile.generate_candidates() ──▶ candidates     │
│    (cap 64, static precondition pruning)                                │
│                                                                         │
│  Step 4: Associative chaining                                           │
│    candidates + memory ──▶ _associative_chain() ──▶ activation_chain   │
│    (spread activation, decay 0.5, max 3 hops)                           │
│                                                                         │
│  Step 5: Mode traversal                                                 │
│    profile.modes ──▶ reachable_modes() ──▶ [mode1, mode2, ...]         │
│                                                                         │
│  Step 6: Projection (per mode, per candidate)                           │
│    For each mode:                                                       │
│      For each candidate:                                                │
│        copy_world(thought_world) → Thought Copy                         │
│        apply_candidate(copy, candidate)                                 │
│        predict_agent_action() for other agents                          │
│        project horizon steps ahead                                      │
│        consult memory at each projected step                            │
│                                                                         │
│  Step 7: Constraint & cost evaluation                                   │
│    For each projected candidate:                                        │
│      evaluate_constraints() → hard/soft violations                      │
│      ConflictResolver.resolve() → conflict events                       │
│      UnknownPolicy → unknown object handling                            │
│      total_violation, cost computed                                     │
│                                                                         │
│  Step 8: Selection                                                      │
│    Sort by (feasible, violation, cost, action_id)                       │
│    Select best feasible candidate                                       │
│                                                                         │
│  Step 9: Trace & episode                                                │
│    Emit DecisionTrace                                                   │
│    Store Episode in MemorySystem                                        │
│    Invoke fail_safe if no feasible candidate                            │
└─────────────────────────────────────────────────────────────────────────┘
```

---

### `core/engine.py` — `Candidate` record (field-by-field)

```python
@dataclass
class Candidate:
    # --- Identification ---
    action_id: str                       # Unique action ID (e.g. "move(e2-e4)")
    schema: str                          # Action schema name (e.g. "move")
    parameters: dict                     # Domain-specific parameters
    agent_id: str                        # Which agent performs this action

    # --- Feasibility ---
    feasible: bool = True                # True if passes all hard constraints
    rejection_reason: str | None = None  # Why rejected (if not feasible)

    # --- Constraint & conflict data ---
    collision_events: list[dict] = field(default_factory=list)
    constraints: list[dict] = field(default_factory=list)
    # Per-constraint evaluation records: {id, violation, detail, hard, ...}
    total_violation: float = 0.0         # Normalized total violation (0-1)
    raw_violation: float = 0.0           # Raw violation before normalization

    # --- Cost ---
    cost: float = 0.0                    # Total weighted cost (0-1)
    cost_breakdown: dict[str, float] = field(default_factory=dict)
    # Per-component costs: {distance: 0.1, step: 0.03, ...}

    # --- Confidence scores ---
    recognition_confidence: float = 1.0  # Confidence in object recognition
    feasibility_confidence: float = 1.0  # Confidence in feasibility assessment
    projection_confidence: float = 1.0   # Confidence in projection accuracy

    # --- Projection data ---
    projection: list[dict] = field(default_factory=list)
    # Step-by-step projection records (world state, events, predictions)
    memories_consulted: list[str] = field(default_factory=list)
    # Episode IDs consulted during projection
    unknown_objects: list[str] = field(default_factory=list)
    # Object IDs that were unknown during projection

    # --- Context ---
    context_changed: bool = False        # True if context facts affected this candidate
    stale: bool = False                  # True if candidate is stale (needs revalidation)
    revalidated: bool = False            # True if candidate was revalidated
    final_world: Any = None              # The projected final world state

    def sort_key(self) -> tuple:
        # Lexicographic: feasible first, then violation, then cost, then action_id
        return (
            0 if self.feasible else 1,
            round(float(self.total_violation), 6),
            round(float(self.cost), 6),
            self.action_id,
        )

    def to_trace(self) -> dict:
        # Serialize to a dict for inclusion in DecisionTrace
        ...
```

---

### `core/engine.py` — `DecisionTrace` record (field-by-field)

```python
@dataclass
class DecisionTrace:
    # --- Identification ---
    trace_id: str                        # Unique trace ID (e.g. "trace_0")
    timestamp: float                     # Wall-clock timestamp
    domain: str                          # Domain name (e.g. "chess")
    snapshot_id: str                     # Snapshot identifier
    world_state_hash: str                # Hash of the input world state

    # --- Mode ---
    mode: str                            # Mode at start of decision
    final_mode: str = ""                 # Mode at end (may differ if switched)

    # --- Results ---
    candidates: list[dict] = field(default_factory=list)
    # All evaluated candidates (serialized via Candidate.to_trace())
    selected: str | None = None          # action_id of selected candidate
    selection_key: tuple | None = None   # The sort_key of the selected candidate
    reason: str = ""                     # Human-readable selection reason

    # --- Working memory ---
    working_memory: list[str] = field(default_factory=list)
    # Object IDs admitted to working memory
    working_memory_details: dict = field(default_factory=list)
    # Detailed working memory info (salience, evictions, etc.)

    # --- Activation ---
    activation_chain: list[dict] = field(default_factory=list)
    # Associative chaining results (memory links activated)

    # --- Context ---
    context_injections: list[str] = field(default_factory=list)
    # Context facts that were applied
    context_injection_details: list[dict] = field(default_factory=list)
    # Detailed context injection info

    # --- Constraints ---
    constraints_overridden: list[str] = field(default_factory=list)
    # Constraint IDs that were overridden

    # --- Mode switches ---
    mode_switches: list[dict] = field(default_factory=list)
    # Mode transitions attempted during this decision
    abandoned_modes: list[str] = field(default_factory=list)
    # Modes that were abandoned (no feasible candidate)

    # --- Unknown objects ---
    unknown_objects: list[str] = field(default_factory=list)
    # Object IDs that were unknown
    unknown_policy_applied: str | None = None
    # Which unknown policy was applied (if any)

    # --- Intentions ---
    intentions: list[dict] = field(default_factory=list)
    # Derived intentions for other agents

    # --- Budget ---
    budget: dict[str, Any] = field(default_factory=dict)
    # {projections: int, elapsed_ms: float, exhausted: bool}
    budget_exhausted: bool = False

    # --- Fail-safe ---
    fail_safe: dict[str, Any] = field(default_factory=dict)
    # Fail-safe result (if invoked): {invoked, hook, result, message, ...}

    # --- Discrepancies ---
    discrepancy_ids: list[str] = field(default_factory=list)
    # Discrepancy records raised during this decision (human retraining log)

    # --- Runtime induction summary (Block 5 extension) ---
    induction: dict[str, Any] = field(default_factory=dict)
    # enabled, inductions_done, max_layers, budget_ms, elapsed_ms,
    # budget_exhausted, records, discrepancy_ids

    # --- Metadata ---
    weights: dict[str, Any] = field(default_factory=dict)
    # Salience and cost weights used
    plugin_versions: dict[str, Any] = field(default_factory=dict)
    # Reader plugin versions used
    configuration_hash: str = ""         # Hash of the engine configuration

    candidate_generation: dict = field(default_factory=dict)
    # Statistics about candidate generation
    mode_attempts: list[dict] = field(default_factory=list)
    # Per-mode attempt details

    def to_dict(self) -> dict:
        # Serialize all fields to a dict
        ...
```

---

### `core/engine.py` — `EngineConfig`

```python
class EngineConfig:
    abandonment_threshold: float = 0.8       # Goal abandonment threshold
    max_projections: int = 1000              # Max Thought Copy projections
    working_memory_capacity: int = 7         # Working memory capacity (Miller's 7±2)
    candidate_cap: int = 64                  # Max candidates per cycle
    horizon: int = 2                         # Projection horizon (steps ahead)
    beam_width: int = 4                      # Beam width for candidate pruning
    budget_ms: float | None = None           # Think-time budget in milliseconds
    salience_weights: dict[str, float] | None = None
    cost_weights: dict[str, float] | None = None
    unknown_policy: Any = None               # UnknownPolicy configuration
    enable_inductive_generalisation: bool = False
    # Opt-in runtime induction during agent interaction (Block 5 extension)
    max_induction_layers: int = 3            # Max induced layer index; 0 disables
    induction_budget_ms: float | None = None # Wall-clock budget per decision
    enable_thought_deductions: bool = False  # Opt-in bidirectional world↔deduction passes
    max_deduction_passes: int = 2            # Max deduction cycles per projection step
    max_deduction_layers: int = 3            # Max evaluate_concept_chain() depth
    max_deduction_bindings: int = 256        # Cap on binding permutations per concept per pass
    include_provisional_deductions: bool = True  # Record provisional matches as read-only
    enable_auto_composition: bool = False    # Opt-in provisional AND concept proposals
    max_auto_compositions: int = 8           # Cap on auto-composition proposals per cycle
```

**Default salience weights:**
| Weight | Value | Meaning |
|--------|-------|---------|
| proximity | 0.25 | How close objects are to the ego |
| relevance | 0.25 | How relevant to current goals |
| novelty | 0.25 | How novel/unexpected the object is |
| threat | 0.25 | How threatening the object is |

**Default cost weights:**
| Weight | Value | Meaning |
|--------|-------|---------|
| progress | 0.4 | Progress toward goal |
| time | 0.2 | Time efficiency |
| distance | 0.2 | Distance traveled |
| risk | 0.1 | Risk level |
| energy | 0.1 | Energy consumption |

---

### `core/engine.py` — `UnknownPolicy`

```python
@dataclass
class UnknownPolicy:
    mode: str = "cautious"           # "strict" | "cautious" | "permissive"
    inflation_radius: float = 1.0    # Radius for inflating unknown object threats
    max_unknown_fraction: float = 0.5 # Max fraction of unknown objects allowed
    on_critical_unknown: str = "fail_safe"  # "fail_safe" | "ask_human" | "stop"

    def to_dict(self) -> dict
```

- **strict**: Unknown objects are treated as potentially dangerous; high threat inflation.
- **cautious**: Unknown objects are treated with moderate caution (default).
- **permissive**: Unknown objects are treated as likely harmless.

---

### `core/engine.py` — `WorkingMemory`

```python
class WorkingMemory:
    def __init__(self, capacity: int = WORKING_MEMORY_CAPACITY)  # capacity = 7
    def admit(self, ...) -> WorkingMemory        # Admit objects by salience
    def access(self, obj_id, now) -> None         # Record access (updates last_accessed)
    def promote(self, obj, salience_value, now) -> None  # Promote object salience
    def details(self) -> dict                     # Diagnostic details
```

**Admission algorithm:**
1. Start with all objects from the world.
2. Pin ego object and goal-relevant objects (they are always admitted).
3. Score remaining objects by salience (weighted sum of proximity, relevance,
   novelty, threat).
4. Admit top-scoring objects up to `capacity` (7).
5. Evict lowest-salience objects if over capacity.

---

### `core/engine.py` — `ThoughtEngine`

```python
class ThoughtEngine:
    def __init__(self,
                 profile: DomainProfile,
                 memory: MemorySystem,
                 config: EngineConfig | None = None,
                 resolver: ConflictResolver | None = None,
                 book: Any = None)
    def decide(self, world: WorldState,
               profile: DomainProfile | None = None,
               trace_id: str = "trace_0",
               context_facts: Any = None) -> dict
```

**Constructor:**
- Stores profile, memory, config (defaults to `EngineConfig()`), resolver, and
  the optional `ObjectBook` used for opt-in runtime induction.
- Registers all conflict rules from `profile.conflict_rules` into the resolver.

**`decide` — the nine-step cycle:**

**Step 1 — Context facts**
- Call `_apply_context_facts(world, profile, context_facts)`.
- This applies incoming context facts on a Thought Copy only.
- Returns a `WorkingState` with the thought world, injection IDs, details,
  touched object IDs, and touched classes.
- The real `world` is never mutated.

**Step 2 — Working memory admission**
- Call `_admit_objects(thought_world, memory, timestamp, salience_weights)`.
- Returns a `WorkingMemory` with admitted objects.
- Ego object and goal-relevant objects are pinned (always admitted).

**Step 3 — Candidate generation**
- Call `profile.generate_candidates(thought_world, agent_id)`.
- Agent ID determined by `_current_agent_id()` (context agent_id, or profile hook,
  or ego_id, or "ego").
- Cap at `CANDIDATE_CAP` (64) candidates.
- Apply static precondition pruning (domain-specific, e.g. no wall moves).

**Step 4 — Associative chaining**
- Call `_associative_chain(thought_world, working_memory, candidates, memory, ...)`.
- Spread activation through `AssociativeIndex` (decay 0.5, max 3 hops,
  threshold 0.2).
- Returns activation chain of memory links.

**Step 5 — Mode traversal**
- Call `profile.fallback_modes(world.mode)` for fallback order.
- Call `reachable_modes(profile.modes, world.mode, fallback)` for traversal order.
- Modes are tried in order; if no feasible candidate in one mode, abandon to next.

**Step 6 — Projection**
- For each mode and each candidate:
  a. `copy_world(thought_world)` → Thought Copy.
  b. `profile.apply_candidate(copy, candidate)` → apply on copy.
  c. `profile.predict_agent_action(copy, agent_id)` → predict other agents.
  d. Project horizon steps ahead (each step: apply predictions, evaluate).
  e. Consult memory at each projected step (`memory.predict_action`).
  f. If `config.enable_inductive_generalisation` is true, attempt bounded
     runtime induction when two agents interact (Block 5 extension; see
     "Runtime induction during agent interaction").
  g. Record projection steps in `candidate.projection`.

**Step 7 — Constraint & cost evaluation**
- For each projected candidate:
  a. Evaluate all constraints via `evaluate_constraint()`.
  b. `ConflictResolver.resolve()` → conflict events.
  c. Apply `UnknownPolicy` for unknown objects.
  d. Compute `total_violation` and `cost` from constraint results.
  e. Mark feasible/infeasible based on hard violations.

**Step 8 — Selection**
- Sort candidates by `sort_key()`: `(feasible, violation, cost, action_id)`.
- Select the first (best) feasible candidate.
- If none feasible in any mode, proceed to fail-safe.

**Step 9 — Trace & episode**
- Emit `DecisionTrace` with all candidates, selected action, reason, fail-safe
  result, budget info, etc.
- Store `Episode` in `MemorySystem`.
- If no feasible candidate in any mode and budget not exhausted, invoke
  `profile.invoke_fail_safe(world)`.

---

### Candidate ranking (sort key)

Candidates are sorted by this tuple (lower is better):

| Position | Component | Meaning |
|----------|-----------|---------|
| 0 | `0 if feasible else 1` | Feasible candidates always rank above infeasible ones |
| 1 | `round(total_violation, 6)` | Lower total constraint violation is better |
| 2 | `round(cost, 6)` | Lower total cost is better |
| 3 | `action_id` | Deterministic alphabetical tie-break |

---

### `core/goal.py` — `Goal` and `GoalStack`

```python
@dataclass
class Goal:
    id: str                          # Goal ID
    description: str                 # Human-readable description
    predicate: Any = None            # Callable to check if goal is satisfied
    priority: float = 0.0            # Higher = more important
    deadline: float | None = None    # Deadline timestamp (None = no deadline)
    parent_goal: str | None = None   # Parent goal ID (for decomposition)
    mode: str = ""                   # Mode this goal applies to
    status: str = "active"           # active | satisfied | abandoned | failed
    created_by: str = "domain"       # human | context | engine
    created_at: float = 0.0          # Creation timestamp
    success_condition: str = ""      # Human-readable success condition
    failure_condition: str | None = None
```

```python
class GoalStack:
    def __init__(self, goals=None) -> None
    def active(self) -> list          # Active goals sorted by priority (desc)
    def top(self) -> Any | None       # Highest-priority active goal
    def summary(self) -> list[str]    # Descriptions of active goals
    def push(self, goal) -> None      # Add or update a goal
    def decompose(self, parent_id, children, mode=None, _depth=0) -> list
    #   Break a parent goal into child goals
    def mark(self, goal_id, status) -> Any | None  # Change goal status
    def evaluate_predicates(self, world) -> list   # Mark satisfied goals
    def resolve_conflicts(self) -> dict[str, Any]  # Resolve goal conflicts
```

**Goal ordering** (`goal_sort_key`):
```
(-priority, deadline is None, deadline, created_at, id)
```
Higher priority first. Goals with no deadline sort before those with one.

**Goals never override hard constraints** (Section 13.6 of ANYA Foundation).

---

### `core/constraint.py` — `Constraint` and evaluation

```python
@dataclass
class Constraint:
    id: str                            # Constraint ID (e.g. "c_king_safety")
    category: str                      # physical | contextual | personal
    scope: str = "global"              # object | route | action | global
    predicate: Any = None              # (projected_world, candidate) -> violation
    weight: float = 1.0                # Weight for soft constraint cost
    hard: bool = True                  # True = filters candidate, False = adds cost
    enabled: bool = True               # Whether constraint is active
    source: str = "domain"             # domain | human | context_feed
    description: str = ""              # Human-readable description
    applies_to: list = field(default_factory=list)
    # Filter: which candidates this applies to
    created_at: float = 0.0
    version: int = 1
```

**Evaluation functions:**

- `resolve_violation(raw) -> (violation: float, detail: str)`
  Normalizes predicate output to `[0, 1]` violation + detail string.
  Accepts: float/int, bool (True=satisfied→0.0, False→violated→1.0),
  `(violation, detail)` tuple, or `{"violation": ..., "detail": ...}` dict.

- `evaluate_constraint(constraint, projected_world, candidate, mode,
                       profile=None) -> dict`
  Evaluates one constraint. Returns trace record with violation, detail,
  error (if predicate raised exception → violation=1.0).

- `aggregate_violations(records) -> dict`
  Aggregates per-constraint records into weighted totals (hard/soft breakdown,
  per-category totals).

- `constraint_applies(constraint, candidate, mode) -> bool`
  Checks if constraint's `applies_to` filter matches the candidate.

- `constraint_is_enabled(constraint) -> bool`
  Checks constraint's `enabled` flag.

- `precedence_order(...) -> list[str]`
  Applies category precedence (physical → contextual → personal).

**Hard vs soft:**
- **Hard constraint** (violation > 0): candidate is infeasible, filtered out.
- **Soft constraint** (violation > 0): adds weighted cost, candidate may still be selected.

**Precedence:** Hard constraints are evaluated before goals and soft penalties.
Within a category, higher-precedence categories win.

---

### `core/mode.py` — `Mode` and mode graph

```python
@dataclass
class Mode:
    id: str                            # Mode ID (e.g. "normal", "explore")
    domain: str                        # Domain name
    active_object_classes: list = []   # Object classes active in this mode
    action_schemas: list = []          # Action schemas allowed in this mode
    constraints: list = []             # Constraint IDs active in this mode
    entry_conditions: list = []        # Conditions to enter this mode
    exit_conditions: list = []         # Conditions to exit this mode
    fail_safe: str = ""                # Fail-safe hook name for this mode
    allowed_transitions: list = []     # Allowed target mode IDs
```

**Mode graph functions:**

- `validate_mode(mode) -> None` — Validates a Mode record (non-empty ID,
  allowed_transitions is a sequence).
- `mode_graph(modes) -> dict` — Validates and returns the full mode table.
  Checks that all transition targets exist in the graph.
- `reachable_modes(modes, current_mode, fallback=None) -> list[str]`
  - BFS from `current_mode` through `allowed_transitions`.
  - Falls back to profile's `fallback_modes` order if graph is absent.
  - Caps at `MAX_REACHABLE_MODES = 1024`.
- `mode_constraint_ids(modes, mode) -> list[str]`
  - Returns constraint IDs active in a given mode.
- `mode_action_schemas(modes, mode) -> list[str]`
  - Returns action schema IDs active in a given mode.

**Hardening bounds:** `MAX_MODES = 4096`, `MAX_TRANSITIONS_PER_MODE = 256`.

---

### `core/policy.py` — Agent policy and prediction

```python
@dataclass
class AgentObservation:
    state_hash: str                    # Hash of world state at observation
    action: str                        # Action the agent took
    outcome: str                       # Outcome (success, failure, etc.)
    timestamp: float = 0.0
    pattern_key: str | None = None     # Optional pattern key for grouping

@dataclass
class StrategyShift:
    old_pattern: str                   # Previous action pattern
    new_pattern: str                   # New action pattern
    episode_id: str                    # Episode where shift was detected
    timestamp: float

@dataclass
class AgentModel:
    agent_id: str                      # Agent identifier
    kind: str                          # "ego" | "opponent"
    
    def add_observation(state_hash, action, outcome, ...) -> None
    def predict(state_hash, step=None, fallback=None,
                fallback_predictor=None, pattern_key=None) -> str | None
    def predict_detailed(state_hash, ...) -> (str | None, float, str)
    #   Returns (predicted_action, confidence, pattern_used)
    def note_prediction(state_hash, predicted, actual, step=None) -> None
    def record_strategy_shift(old_pattern, new_pattern, episode_id) -> None
    def update_accuracy(correct, total) -> None
```

**Prediction algorithm (Section 8.5):**

1. **Exact pattern** — Look up the most frequent action for this `state_hash`.
   Confidence = count / total observations for this state.
2. **Optional near pattern** — If a profile-supplied metric exists, find the
   nearest state hash within limit. Confidence = base × 0.8.
3. **Fallback** — Return the most frequent overall action, or a supplied
   `fallback_predictor` callable.
4. **Exploration** — While `step < exploration_until`, return fallback action
   (encourages trying new actions early).

**Strategy shifts:** Two consecutive prediction mistakes (predicted ≠ actual)
log a `StrategyShift` and enter a short exploration window.

**Hardening bounds:**
| Bound | Value | Meaning |
|-------|-------|---------|
| MAX_OBSERVATIONS | 10000 | Max observations per agent model |
| MAX_PATTERN_TABLE_ENTRIES | 5000 | Max pattern entries |
| MAX_STRATEGY_SHIFTS | 1000 | Max strategy shifts recorded |
| MAX_NEAREST_SCAN | 2000 | Max entries to scan for near pattern |

```python
def derive_intentions(...) -> list[dict]
```
Derives predicted intentions from agent observations. Returns intention dicts
with `agent_id`, `intent`, `confidence`.

---

### Complete decision trace example (chess)

```
DecisionTrace trace_chess_0  domain=chess  mode=normal
  world_state_hash: a3f7c2...
  snapshot_id: chess_0:a3f7c2

Working memory (4 objects):
  wp_e2 (salience=0.85, pinned=ego)
  wp_d2 (salience=0.72)
  bk_e8 (salience=0.61, pinned=goal-relevant)
  bq_d8 (salience=0.58)

Activation chain (3 links):
  → episode_042: previous e2-e4 in similar position
  → episode_087: opponent replied Nf6 after e2-e4
  → concept_white_pawn: piece properties

Candidates in normal mode (8 evaluated):
  move(e2-e4)      FEASIBLE  violation=0.00  cost=0.120  ← SELECTED
  move(d2-d4)      FEASIBLE  violation=0.00  cost=0.150
  move(Nb1-c3)     FEASIBLE  violation=0.00  cost=0.180
  move(Ng1-f3)     FEASIBLE  violation=0.00  cost=0.190
  move(c2-c4)      FEASIBLE  violation=0.00  cost=0.210
  ... (infeasible candidates filtered by king safety)

SELECTED: move(e2-e4)  (mode=normal)
  reason: lowest cost among feasible candidates
  projection:
    step 1: white plays e2-e4
    step 2: black replies Nf6 (predicted from memory)
    step 3: evaluate position → king safe, material neutral
Final mode: normal
Budget: projections=8, elapsed_ms=3.2, exhausted=False
```

---

## Block 5 — Memory & Teaching: remembering only, no learning

### Purpose

Remember every decision cycle as an `Episode`, cluster unrecognized objects
into the Unknown Bucket, accept one-shot human-taught rules, log discrepancies
for human retraining, and persist everything atomically.

Block 5 also hosts the deterministic inductive-generalisation extension
(`core/generalize.py`): human-triggered multi-instance generalisation, concept
layers/chaining, and opt-in runtime induction during agent interaction. It
proposes explainable, provisional concepts; it is not neural or autonomous
learning, and any induced concept without an executable rule is logged and
never acted upon.

---

### Data flow: memory and teaching

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Block 5 subsystems                                                     │
│                                                                         │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────────┐    │
│  │   Episode       │  │  Associative    │  │   UnknownBucket     │    │
│  │   (one decision │  │  Index          │  │   (leader clustering) │    │
│  │   cycle record) │  │  (key→episode   │  │                     │    │
│  │                 │  │   index)        │  │  unknown → cluster    │    │
│  │  world_before   │  │  spread         │  │  cluster → ready →  │    │
│  │  world_after    │  │  activation     │  │  taught → archived  │    │
│  │  actions        │  │  (decay 0.5,    │  │                     │    │
│  │  observations   │  │   max 3 hops)   │  │  teach → concept    │    │
│  │  outcome        │  │                 │  │                     │    │
│  └─────────────────┘  └─────────────────┘  └─────────────────────┘    │
│           │                   │                     │                   │
│           │                   │                     │                   │
│           ▼                   ▼                     ▼                   │
│    ┌─────────────────────────────────────────────────────────┐        │
│    │           MemorySystem (ties it all together)           │        │
│    │  add_episode()  observe()  predict_action()             │        │
│    │  query_memory()  add_to_bucket()  stats()               │        │
│    └─────────────────────────────────────────────────────────┘        │
│           │                                                           │
│           ▼                                                           │
│    ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────────┐ │
│    │   Teacher       │  │   Persistence   │  │  Generalize         │ │
│    │   compile_rule, │  │   atomic save/  │  │  (Block 5 extension)│ │
│    │   teach_instance│  │   load, fsync,  │  │  LGG, concept       │ │
│    │   deduce_from   │  │   quarantine    │  │  layers, induction  │ │
│    └─────────────────┘  └─────────────────┘  └─────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
```

---

### `core/memory.py` — `Episode` record (field-by-field)

```python
@dataclass
class Episode:
    # --- Identity ---
    id: str                              # Unique episode ID
    schema_version: int = 1              # Schema version (currently 1)
    timestamp: float = 0.0               # Wall-clock timestamp

    # --- Domain context ---
    domain: str = ""                     # Domain name (e.g. "chess")
    mode: str = ""                       # Mode during this decision

    # --- World state hashes ---
    world_state_before_hash: str = ""    # Hash of world before decision
    world_state_after_hash: str = ""     # Hash of world after decision

    # --- Snapshots ---
    object_snapshot: list = field(default_factory=list)
    # Serialized object states at decision time
    thought_chain: list = field(default_factory=list)
    # Step-by-step thought records (candidates evaluated, projections)

    # --- Observations ---
    agent_observations: list = field(default_factory=list)
    # Observed agent actions: {agent_id, state_hash, action, outcome, ...}
    self_actions: list = field(default_factory=list)
    # Actions taken by ego: {action_id, schema, parameters, outcome, ...}

    # --- Tags and outcome ---
    context_tags: list = field(default_factory=list)
    # Tags for indexing (mode, outcome, concepts, etc.)
    outcome: str = "no_op"               # success | failure | abandoned | fail_safe | no_op
    rejection_reason: str | None = None  # Why rejected (if applicable)

    # --- Concept tracking ---
    concept_versions: dict = field(default_factory=dict)
    # Concept name → version at decision time
```

#### `Episode` lifecycle

```
Decision made  ──▶  Episode created  ──▶  MemorySystem.add_episode()
                                                    │
                                                    ▼
                                          _update_models_from_episode()
                                                    │
                                          ┌─────────┴─────────┐
                                          │                   │
                                          ▼                   ▼
                                  AgentModel.update()   AssociativeIndex.add_episode()
                                          │                   │
                                          ▼                   ▼
                                  pattern table     (key_type, key_value) postings
                                          │                   │
                                          └─────────┬─────────┘
                                                    │
                                                    ▼
                                          If eviction needed:
                                          index.rebuild() (clean evicted postings)
```

---

### `core/memory.py` — `AssociativeIndex`

```python
class AssociativeIndex:
    def __init__(self) -> None
    def rebuild(self, episodes: list[Episode]) -> None
    def add_episode(self, episode: Episode) -> None
    def clear(self) -> None
    def stats(self) -> dict[str, Any]
    def query(self, keys: list[tuple[str, str]], top_k: int = 10
              ) -> list[tuple[Episode, float, list[dict[str, Any]]]]
```

#### Indexing: `_make_keys(episode)`

Extracts `(key_type, key_value)` pairs from an episode:

| Key Type | Source | Example |
|----------|--------|---------|
| `mode` | episode.mode | `("mode", "normal")` |
| `outcome` | episode.outcome | `("outcome", "success")` |
| `context` | episode.context_tags | `("context", "time_pressure")` |
| `concept` | episode.concept_versions keys | `("concept", "white_pawn")` |
| `agent` | agent_observations / self_actions agent_id | `("agent", "agent_1")` |
| `action` | agent_observations / self_actions action | `("action", "move")` |
| `signature` | object_snapshot signature channels | `("signature", "shape:0.12:0.34:...")` |
| `state_hash` | world_state_before/after_hash | `("state_hash", "a3f7c2...")` |

#### Spread activation query

```python
def query(self, keys, top_k=10) -> list[(Episode, score, activation_paths)]
```

1. Score each key using `_key_score(key_type, key_value)`:
   - Based on frequency and recency of the key in the index.
2. Spread activation through the graph (decay 0.5, max 3 hops, threshold 0.2).
3. Return top-k episodes by activation score, with their activation paths.

**Hardening bounds:** `MAX_HOPS = 3`, `ACTIVATION_DECAY = 0.5`,
`ACTIVATION_THRESHOLD = 0.2`, `DEFAULT_TOP_K = 10`.

---

### `core/memory.py` — `UnknownCluster` and `UnknownBucket`

```python
@dataclass
class UnknownCluster:
    cluster_id: str                      # e.g. "cluster_0001"
    count: int                           # Number of items in cluster
    mean_signature: dict                 # Average signature of cluster members
    variance: float                      # Signature variance within cluster
    status: str                          # collecting | ready | taught | archived
    sample_ids: list = field(default_factory=list)
    # IDs of items in this cluster
    first_seen: float = 0.0              # Timestamp of first item
    last_seen: float = 0.0               # Timestamp of last item
```

```python
class UnknownBucket:
    def __init__(self,
                 radius: float = 0.2,           # Max distance to join cluster
                 max_clusters: int = 100,       # Max active clusters
                 ready_for_teaching: int = 3)   # Items needed to be "ready"

    def add(self, item: dict[str, Any]) -> str           # Returns cluster ID
    def mark_taught(self, cluster_id) -> UnknownCluster | None
    def cluster_members(self, cluster_id) -> list[dict]
    def ready_clusters(self) -> list[UnknownCluster]
```

#### Leader clustering algorithm

1. **For each new item** (unrecognized object with signature):
   a. Compute `comparison` dict from item's signature or domain_state.
   b. Compare against each existing active cluster's `mean_signature` using
      `signature_distance()`.
   c. Find the closest cluster within `radius` (0.2).
   d. If found: add item to that cluster, update `count`, `sample_ids`,
      `mean_signature`, `variance`, `last_seen`.
   e. If not found: create a new cluster with `count=1`, status `"collecting"`.
2. **Update cluster status:**
   - `count >= ready_for_teaching (3)` → `"ready"` (human can teach)
3. **Cap active clusters:** If > `max_clusters` (100), merge two closest clusters.
4. **Split high-variance clusters:** If `count >= 50` AND `variance > 0.1`, split.

#### Cluster status lifecycle

```
┌─────────────┐  count >= 3  ┌─────────────┐  human teaches  ┌─────────────┐
│ collecting  │─────────────▶│    ready    │────────────────▶│   taught    │
└─────────────┘              └─────────────┘                 └──────┬──────┘
                                                                    │
                                                                    ▼
                                                             ┌─────────────┐
                                                             │  archived   │
                                                             └─────────────┘
```

---

### `core/memory.py` — `MemorySystem`

```python
class MemorySystem:
    def __init__(self,
                 max_episodes: int = 100000,
                 max_episode_age_seconds: float | None = None)

    def add_episode(self, episode: Episode) -> None
    def add_episodes(self, episodes: list[Episode]) -> None
    def observe(self, agent_id, state_hash, action, outcome,
                pattern_key=None, step=None, episode_id="") -> None
    def predict_action(self, agent_id, state_hash, step=None,
                       fallback=None, fallback_predictor=None,
                       pattern_key=None) -> str | None
    def query_memory(self, keys, top_k=10) -> list
    def add_to_bucket(self, item: dict[str, Any]) -> str
    def get_agent_model(self, agent_id: str) -> AgentModel
    def stats(self) -> dict[str, Any]
```

#### `add_episode` flow

1. Append episode to `self.episodes`.
2. Call `_update_models_from_episode()`:
   - For each `agent_observation`: call `AgentModel.observe()`.
   - For each `self_action`: call `AgentModel.observe()`.
3. If eviction was needed (`_evict_if_needed()` returned True):
   - Rebuild `AssociativeIndex` from all remaining episodes.
4. Otherwise: incrementally add episode to index.

**Eviction:** When `len(episodes) > max_episodes` (100000), remove oldest episodes.
If `max_episode_age_seconds` is set, also remove episodes older than the cutoff.

#### `stats()` returns:
```python
{
    "episode_count": int,
    "max_episodes": int,
    "evicted_count": int,
    "agent_model_count": int,
    "bucket_cluster_count": int,
    "index_stats": {...}
}
```

---

### `core/teacher.py` — One-shot teaching (`compile_rule`)

```python
def compile_rule(rule_text: str, book: Any,
                 bucket_members: list[dict] | None = None,
                 positive_example: Any = None,
                 negative_examples: list[Any] | None = None,
                 bucket: Any = None,
                 cluster_id: str | None = None,
                 memory: Any = None) -> Concept
```

#### Compilation pipeline

```
rule_text ──▶ parse_rule() ──▶ RuleAST
                                                │
                                                ▼
                              ┌─────────────────┴─────────────────┐
                                                            │
                                                            ▼
                                      Validate concept name not already active
                                                            │
                                                            ▼
                                      Handle base concept inheritance
                                                            │
                                                            ▼
                                      Build signature templates from
                                      positive_example OR bucket_members
                                                            │
                                                            ▼
                                      Validate: positive example must match,
                                      negative examples must NOT match
                                                            │
                                                            ▼
                                      Create Concept, add to book
                                                            │
                                                            ▼
                                      Return Concept
```

#### Rule language grammar

```
concept <name>:
  [base <base_name>]
  when <predicate> [, <predicate> ...]
  must_not <predicate> [, <predicate> ...]
  properties <key>: <value> [, <key>: <value> ...]
  actions <action> [, <action> ...]
  threshold <float>
```

**Example (terrain mountain):**
```
concept mountain:
  when has_property(terrain_type, mountain)
  properties symbol: mountain, terrain_type: mountain
  actions []
  threshold 0.3
```

**Supported predicates** (built-in, in `core/teacher.py`):
- `object_is(<class>)` — object's class_name matches
- `has_property(<key>, <value>)` — domain_state or metadata has key=value;
  dotted paths such as `material.rigid` and `supertype` are supported
- `has_color(<color>)` — object has the given color
- `color_of(<target>)` — get object's color
- `material(<target>)` — check material
- `material_of(<obj>, <target>)` — check another object's material
- `has_colors(<c1>, <c2>)` — object has both colors
- `size_is(<size>)` — object size matches
- `position_is(<pos>)` — object position matches
- `agent_is(<agent>)` — object's agent_id matches
- `near(<obj>, <dist>)` — object is near another object
- `attached_to(<obj>)` — object is attached to another
- `same_agent(<obj1>, <obj2>)` — two objects share an agent

**Validation:**
- Positive example must match the rule (else `TeacherError`).
- Each negative example must NOT match the rule (else `TeacherError`).
- Line/column locations reported on syntax errors.

**Hardening limits:**
| Limit | Value |
|-------|-------|
| MAX_PREDICATES_PER_RULE | 256 |
| MAX_RULE_CHARS | 65536 |
| MAX_PREDICATE_ARGS | 64 |
| MAX_RULES_PER_CONCEPT | 1024 |
| MAX_ACTIONS_PER_RULE | 256 |

**No `eval`, no `exec`, no dynamic imports, no LLM.** The compiled rule is stored
as JSON AST nodes (`RuleAST`) and evaluated by `match_rule_against_object()`.

#### Spec serialization

- `predicate_to_spec(predicate) -> dict` — Serialize Predicate to JSON-safe dict.
- `predicate_from_spec(spec) -> Predicate` — Deserialize.
- `rule_to_spec(ast) -> dict` — Serialize RuleAST.
- `rule_from_spec(spec) -> RuleAST` — Deserialize.
- `match_rule_spec(spec, obj, book=None, world=None) -> bool` — Evaluate spec.
  Generalised specs with a `roles` list evaluate a `{role: Object}` mapping
  via `match_concept_against_objects()`; single-role specs also accept one
  object directly.

---

### No autonomous learning; discrepancy log for human retraining

ANYA does NOT self-learn. No autonomous learning loop runs in the engine, and
there is no `learn()` step in the decision loop. ANYA does not improve through
experience, does not adapt to new domains automatically, and does not learn
from its mistakes. Every improvement requires a human to manually edit domain
code (constraints, actions, reader, config) or teach a concept with
`compile_rule()`.

Discrepancies — misclassifications, unknown objects later taught, prediction
errors, rejected teacher rules, constraint contradictions, fail-safes,
human-flagged decisions, and unruled induced concepts (`unruled_concept`) —
are appended to `data/discrepancies.jsonl` with the linked episode and
DecisionTrace ids. Logging never changes behavior. A human
reviews the log, fixes the cause in domain code or via the Teacher, and
records the resolution on the discrepancy.

The `Object.state` field `source` can be `"domain"`, `"human"`, or
`"context_feed"` — never `"learned"`.

---

### `core/generalize.py` — Inductive generalisation (Block 5 extension)

Deterministic attribute-based deduction — **not** neural learning. Given one or
more taught instances (N objects observed over M steps), ANYA generalises
specific object names into variables, promotes concrete class names to shared
supertypes, and captures spatiotemporal relations across time steps.

**`generalise_from_multiple(positives, negatives=None, label="concept",
min_confidence=0.5)`**

1. **Structural alignment**: map object roles across instances by shared
   supertype, attributes, and relations (e.g. `ball` in instance 1 ↔ `car`
   in instance 2 → both `obj_1`). Relation targets are normalised to aligned
   role names.
2. **Multi-example LGG**: keep attributes identical across ALL positives;
   drop anything that varies.
3. **Negative refinement**: add `must_not` constraints for material or
   affordance features that differ in negatives (including material keys
   whose value differs from the positive LGG).
4. **Compile**: emit an executable `recognizer_spec` (role-aligned
   predicates, per-role supertypes, all relation targets, negative
   `must_not`, and a minimum trajectory length when positives carry
   trajectories) for runtime matching.

Returns a `Concept` with `status="provisional"`, `proposed_by="induction"`,
`layer="deduced"`.

**`extract_instance_descriptor(instance_id, objects, steps, label)`** (returns
an `InstanceDescriptor`), **`extract_object_descriptor(obj)`** (one object's
symbolic descriptor), and **`align_instances(instances)`** (aligns object IDs
to shared `obj_1`, `obj_2`, ... roles) are descriptor and alignment helpers.

**`generalise_instance(objects, label, steps=None, min_confidence=0.5)`** —
single-instance wrapper around `generalise_from_multiple()`.

**`match_concept_against_objects(recognizer_spec, bound_objects, book=None)`**
— evaluate a compiled rule against a `{role: Object}` mapping at runtime.

**`concept_has_executable_rule(concept)`** — True when a concept has a
`recognizer_spec` or a parseable `human_rule`.

**`refine_concept(concept, correction, new_label=None)`** — apply a human
correction to a proposed concept, recording a version snapshot.

**`evaluate_concept_chain(concept, bound_objects, book, max_layers=3,
current_layer=0)`** — evaluate a concept through its own rule, parent lineage,
and composition bases, returning `(matched, chain_trace)`. Composition
`parameters.role_map` maps base roles onto global bound-object roles.

**`log_unruled_concept(memory, concept, domain, decision_trace_id=None,
objects_involved=None, reason=..., episode_id=None)`** — record a concept with
no executable rule as an `unruled_concept` discrepancy and return its ID (or
`None` when no memory is supplied); the concept is not acted upon.

**`induce_from_interaction(objects, label, book, steps=None, max_layers=3,
memory=None, domain="engine", decision_trace_id=None, min_confidence=0.5,
parent_concept=None, episode_id=None)`** — engine-triggered runtime induction
entry point. Returns `{"concept", "induced", "logged_unruled", "has_rule",
"discrepancy_id", "reason", "layer_index"}`; returns `reason="layer_cap"`
without creating a concept when the layer cap is exceeded.

**`teach_instance(objects, label, book, steps=None, min_confidence=0.5,
memory=None, domain="teacher")`** (`core/teacher.py`) — creates layer 0 (human
rule) + layer 1 (ANYA deduced, named `label::L1`) concepts in the book.
Raises `TeacherError` if `label` already exists or no objects are supplied.

**`deduce_from(parent_concept, objects, book, label=None, steps=None,
min_confidence=0.5, max_layers=3)`** — creates additional deduced layers
(`label::L{n}`) chained via `parent_concept` and `concept_chain`; raises
`ValueError` when the next layer exceeds `max_layers` and reuses an identical
existing layer instead of overwriting it.

### Runtime induction during agent interaction

When `EngineConfig.enable_inductive_generalisation` is `True` (default
`False`), the Thought Engine attempts inductive generalisation during
projection whenever two agents interact (ego + opponent). This happens inside
`_project_candidate` and is bounded by:

- **`max_induction_layers`** (default 3, clamped to >= 0) — caps the deduction
  layer index (`layer_index <= max_induction_layers`; `0` disables runtime
  induction).
- **`induction_budget_ms`** (default `None`) — wall-clock time budget per
  decision for all inductions combined.

Repeated interactions are deduplicated within a decision cycle, and existing
human or induced concepts are never overwritten (matching induced concepts are
reused; otherwise a unique `::L{n}` / `::2` name is used). Runtime-induced
concepts start at layer 1 (or `parent.layer_index + 1`) as `provisional`.

If an induced concept has no executable rule (no parseable `human_rule` and no
`recognizer_spec`), it is **logged as an `unruled_concept` discrepancy**
(severity `info`) but **not acted upon** — it stays `provisional` and never
becomes an active constraint. Its discrepancy ID is included in
`DecisionTrace.discrepancy_ids` and `DecisionTrace.induction.discrepancy_ids`.
The engine never silently changes its behavior from an induced concept; a
human must review and promote it.

`evaluate_concept_chain()` walks `parent_concept` and `composition` links up to
`max_layers` parent/composition hops (depth 0 is the evaluated concept;
`max_layers=3` reaches from a layer-3 deduction to its layer-0 human root;
`max_layers=0` evaluates only the concept itself). A concept's own executable
rule is primary; explicit composition (`AND`/`OR`) constrains the match when
present, and parent lineage contributes provenance and fallback. Composition
`parameters.role_map` (base name → `{base_role: bound_role}`) remaps base
concept roles onto shared bound objects (e.g. a base `obj_1` can bind to
global `obj_3`). An unruled root evaluates to `False`; an unruled ancestor
inside a parent chain is neutral. For explicit composition bases, however,
missing, cyclic, or unruled bases evaluate as `False`: `AND` requires every
base to match (so a missing/unruled base fails the composition), while `OR`
matches when any base matches.

> **Live demo:** `demos/visualize_av_deduction.py` (see
> `docs/18_av_deduction_demo.md`) evaluates `APPROACHES ∧ BLOCKS → STOPS_AT`
> on every tick of an AV corridor scene, displaying per-concept match status,
> the chain trace, and the Thought Engine decision trace in a PySide6 + pygame
> visualiser. This is the same `evaluate_concept_chain()` call wrapped in a
> live UI.
>
> **Note (opt-in Thought-Copy deductions):** By default
> (`enable_thought_deductions=False`), `evaluate_concept_chain()` is for
> observation and explainability only. When `enable_thought_deductions=True`
> and a `book` is passed to `ThoughtEngine`, each projection step runs a
> bounded bidirectional loop inside the Thought Copy (`WorldState.deductions`):
> `profile.derive_relations()` grounds spatiotemporal relations from geometry,
> `evaluate_concept_chain()` records matches, and **only `status == "active"`
> (human-promoted)** concepts invoke `profile.apply_deduction_effect()` to feed
> consequences back into the Thought Copy. `provisional` concepts remain
> read-only observations.

The `DecisionTrace` gains an `induction` summary field:
`enabled`, `inductions_done`, `max_layers`, `budget_ms`, `elapsed_ms`,
`budget_exhausted`, `records`, `discrepancy_ids`.

#### Bidirectional Thought-Copy deductions & auto-composition (`deduction_world_interaction`)

Deductions can participate directly inside each Thought Copy via
`WorldState.deductions` (isolated by `copy_world()`). Two optional
`DomainProfile` hooks (default no-ops) bridge geometry and concepts:

- `derive_relations(world) -> int` — refreshes spatiotemporal relations
  (`approaches`, `blocks`, `hits`, etc.) from current Thought Copy state.
- `apply_deduction_effect(world, deduction) -> bool` — applies an **`active`**
  (human-promoted) deduction's consequence back onto the Thought Copy.
  `provisional` concepts are never passed here.

When `EngineConfig.enable_thought_deductions=True` (default `False`) and
`book` is passed to `ThoughtEngine`, `_run_thought_deduction_cycle()` runs
after every projection step in `_project_candidate()` with synchronous
end-of-pass effect application (so pass results never depend on concept name
ordering), bounded by `max_deduction_passes` (default `2`),
`max_deduction_layers` (default `3`), and `max_deduction_bindings` (default
`256` binding permutations per concept per pass; `0` = unlimited). Only
`active` and `provisional` concepts are evaluated (`disputed`/`retired` are
skipped); rule-backed concepts (`recognizer_spec` or `human_rule`) and
compositions are both admitted. Truncated binding enumeration appends a
`deduction_binding_truncated` step event and increments
`DecisionTrace["deductions"]["bindings_truncated"]`. Matches are recorded on
`projected.deductions`, `step_record["deductions"]`, `Candidate.deductions`,
and `DecisionTrace["deductions"]` (which also includes `max_bindings`,
`bindings_truncated`, and `auto_composed`). `include_provisional_deductions`
(default `True`) keeps `provisional` matches visible as read-only observations.
Each projected step advances `projected.step`/`timestamp` before running the
cycle so `world.step` matches each record's `step` (1..N). Deduction records
round-trip through `save_world()`/`load_world()` but are excluded from
`state_hash()` as derived observations.

When `EngineConfig.enable_auto_composition=True` (default `False`),
`compose_concepts_from_matches()` proposes **`provisional`** `AND` composed
concepts from pairs of distinct non-composed concepts that matched in the same
step and share at least one object ID (deduplicated by canonical
`(bases, role_map)`, skipping self/lineage/retired pairs, bounded by
`max_auto_compositions`, default `8`, and `max_slots=6`). During projection the
engine calls the helper with `add_to_book=False`: proposals are emitted only on
the decision trace (each includes a serializable `definition`) and are
deduplicated across the decision, so projection never mutates the shared
`ObjectBook`. Direct callers retain the default `add_to_book=True` when they
explicitly want to add a provisional concept.

The reference AV profile (`domains/av/config.py`) implements both hooks:
`AVProfile.derive_relations()` computes `approaches`, `blocks`, and `hits`
from positions and velocities, and `AVProfile.apply_deduction_effect()` stops
`obj_1` and records `must_yield_to` on active `STOPS_AT` or marks
`impact_stopped` + `impacted` on active `COLLISION` (handled as a hard
violation in `domains/av/constraints.py`).

---

### `core/persistence.py` — Atomic save/load

All writes use the **atomic write protocol**: write to temp file → fsync →
rename → fsync directory. This ensures crashes never leave corrupted files.

#### Save/load functions

```python
# Books
def save_book(book: ObjectBook, path: str) -> None
def load_book(path: str) -> ObjectBook

# Worlds
def save_world(world: WorldState, path: str) -> None
def load_world(path: str) -> WorldState

# Episodes
def append_episode(path: str, episode: dict) -> None
def load_episodes(path: str) -> list

# Traces
def append_trace(path: str, trace: dict) -> None
def load_traces(path: str) -> list

# Agent models
def save_agents(models: Any, path: str) -> None
def load_agents(path: str) -> dict

# Unknown buckets
def save_unknown_bucket(bucket: Any, path: str) -> None
def load_unknown_bucket(path: str) -> Any

# Lifecycle
def backup(path: str) -> str
def restore_backup(path: str) -> None
def migrate_file(...) -> None
```

#### Corruption handling

- **Quarantine:** Corrupt files are moved to a quarantine directory, not
  silently ignored.
- **Envelope format:** All persisted records use JSONL envelopes with headers
  for type safety and version tracking.
- **Serialization:** Objects, goals, constraints are serialized/deserialized
  via `_serialize_object` / `_deserialize_object` etc.

#### Safe mode

```python
def enter_safe_mode(reason: str) -> None      # Quarantine writes, reject new episodes
def acknowledge_safe_mode() -> None           # Resume normal operation
def is_safe_mode() -> bool                    # Check if in safe mode
```

---

### `core/errors.py` — Error hierarchy

```
AnyaError (base)
├── PerceptionError           # Reader/perception failure
├── ConceptError              # Concept-related failure
│   └── TeacherError          # Reject teacher edit (defined in core/teacher.py)
├── PersistenceError          # Save/load failure
├── ProjectionError           # Thought Copy projection failure
├── PluginError               # Plugin registration/selection failure
└── FailSafeRequired          # Three consecutive reader failures
```

Each error carries context (rule, line, column, value) so failures are
traceable to a specific source.

---

### Complete memory cycle example (terrain mountain teaching)

```
Step 1: Object matches no concept → UNKNOWN
  mountain_object (signature=[0.12, 0.34, ...]) → ObjectBook.classify() → UNKNOWN
  hill_object → UNKNOWN
  plain_object → UNKNOWN
  sea_object → UNKNOWN

Step 2: All four enter UnknownBucket
  MemorySystem().bucket.add(mountain_item) → cluster_0001 (collecting, count=1)
  MemorySystem().bucket.add(hill_item) → cluster_0001 (collecting, count=2)
  MemorySystem().bucket.add(plain_item) → cluster_0001 (count=3, status="ready")
  MemorySystem().bucket.add(sea_item) → cluster_0001 (count=4, status="ready")

Step 3: Cluster reaches ready_for_teaching (3)
  All four terrains cluster together (each within `radius = 0.2` of the mean).
  cluster_0001: count=4, status="ready"

Step 4: Human teaches via compile_rule
  rule_text = "concept mountain: when has_property(terrain_type, mountain)..."
  concept = compile_rule(rule_text, book, positive=mountain_object,
                         negative=[hill, plain, sea], bucket, cluster_0001, memory)
  book.add(concept)

Step 5: Cluster marked taught/archived
  MemorySystem().bucket.mark_taught("cluster_0001")
  cluster_0001: status="archived"

Step 6: New mountain object recognized
  new_mountain_object → ObjectBook.classify() → MATCH (concept=mountain,
  confidence >= 0.5)
  hill_object → UNKNOWN (rejected)
```

---

## Cross-block data flow: complete end-to-end example

Here is how all five blocks interact during a single chess decision cycle:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  CYCLE: White to move, king on e1, black to move next                       │
└─────────────────────────────────────────────────────────────────────────────┘

┌──────────────┐      ┌──────────────┐      ┌──────────────┐
│  Block 1     │      │  Block 2     │      │  Block 3     │
│  Reader      │      │  Object Book │      │  Thought Copy│
│  ┌─────────┐ │      │  ┌─────────┐ │      │  ┌─────────┐ │
│  │ FEN →   │ │      │  │ Match   │ │      │  │ copy_   │ │
│  │ Objects │ │      │  │ white_p │ │      │  │ world() │ │
│  │ white_p │ │      │  │ awn →   │ │      │  │ → copy  │ │
│  │ awn     │ │      │  │ MATCH   │ │      │  │ 1       │ │
│  └─────────┘ │      │  │ black_k │ │      │  └─────────┘ │
│  Object     │      │  │ ing →   │ │      │  │ apply   │ │
│  records    │      │  │ MATCH   │ │      │  │ e2-e4   │ │
│             │      │  └─────────┘ │      │  └─────────┘ │
│             │      │  Concepts:   │      │  ┌─────────┐ │
│  ▼          │      │  32 pieces,  │      │  │ copy_   │ │
│             │      │  version 1   │      │  │ world() │ │
│             │      │              │      │  │ → copy  │ │
│             │      │  ▼          │      │  │ 2       │ │
│             │      │  MATCH      │      │  │         │ │
│             │      │  results    │      │  │ predict │ │
│             │      │             │      │  │ black   │ │
│             │      │             │      │  │ reply   │ │
│             │      │             │      │  └─────────┘ │
│             │      │             │      │  ┌─────────┐ │
│             │      │             │      │  │ eval    │ │
│             │      │             │      │  │ constraint││
│             │      │             │      │  └─────────┘ │
└──────────────┘      └──────────────┘      └──────────────┘
        │                     │                     │
        │                     │                     │
        └─────────┬───────────┴──────────┬──────────┘
                  │                      │
                  ▼                      ▼
        ┌─────────────────────────────────────────┐
        │  Block 4 — Thought Engine               │
        │                                         │
        │  Step 1: Context facts                  │
        │  Step 2: Working memory (4 objects)     │
        │  Step 3: Candidates (8 legal moves)     │
        │  Step 4: Associative chaining (3 links) │
        │  Step 5: Mode traversal (normal only)   │
        │  Step 6: Projection (2 Thought Copies)  │
        │  Step 7: Constraints (king safety hard) │
        │  Step 8: Selection (e2-e4, cost=0.120)  │
        │  Step 9: Trace + Episode                │
        └─────────────────────────────────────────┘
                  │
                  ▼
        ┌──────────────────┐
        │  Block 5 — Memory│
        │  • Store Episode │
        │  • Update Agent  │
        │    Model         │
        │  • Index keys    │
        └──────────────────┘
```

### Block-by-block responsibility matrix

| Responsibility | Block 1 | Block 2 | Block 3 | Block 4 | Block 5 |
|----------------|---------|---------|---------|---------|---------|
| Perceive raw input | ✅ | | | | |
| Recognize objects | | ✅ | | | |
| Copy world | | | ✅ | | |
| Resolve conflicts | | | ✅ | | |
| Generate candidates | | | | ✅ | |
| Project ahead | | | ✅ | ✅ | |
| Evaluate constraints | | | | ✅ | |
| Rank candidates | | | | ✅ | |
| Select action | | | | ✅ | |
| Emit trace | | | | ✅ | |
| Store episode | | | | | ✅ |
| Cluster unknowns | | | | | ✅ |
| Teach concepts | | | | | ✅ |
| Induce concepts (Block 5 extension) | | | | | ✅ |
| Persist data | | | | | ✅ |

---

## Domain profile — the single extension point (deep dive)

Every domain supplies one `DomainProfile` (`core/profile.py`). It is the only
place domain-specific code touches the core. The core reads only these fields
and hooks; it never imports a domain module.

### `DomainProfile` field-by-field

```python
@dataclass(frozen=True)
class DomainProfile:
    # --- Identification ---
    name: str                          # Domain identifier (e.g. "chess", "maze")

    # --- State definition ---
    state_schema: dict                 # Which domain_state fields are canonical
    #   Example: {"fields": ["symbol", "color", "square", "has_moved"]}
    state_space: str                   # "metric" | "grid" | "graph" | "symbolic" | "custom"
    time_kind: str                     # "continuous" | "discrete" | "event"

    # --- Recognition ---
    signature_channels: dict           # name → SignatureChannel (max 256)
    relation_vocabulary: dict          # relation name → predicate (max 4096)

    # --- Actions ---
    action_schemas: list               # ActionSchema list (max 4096)
    conflict_rules: list               # ConflictRule list (max 4096)

    # --- Policy ---
    policy_features: dict              # Policy configuration
    teacher_predicates: dict           # Custom predicates for teaching (max 1024 rules)

    # --- Modes ---
    modes: dict                        # mode_id → Mode record (max 4096 modes)

    # --- Constraints ---
    constraints: list                  # Constraint list (max 4096)
    constraint_precedence: list        # Category order (default: physical, contextual, personal)

    # --- Fail-safe ---
    fail_safe: str                     # Hook name (e.g. "game_over", "freeze_at_position")

    # --- Configuration ---
    configuration: dict                # Weights, thresholds, unknown policy (max 1024 keys)
```

### `SignatureChannel`

```python
@dataclass(frozen=True)
class SignatureChannel:
    name: str                          # Channel name (e.g. "shape", "movement")
    length: int                        # Vector length (e.g. 41, 52, 20)
    extractor: Callable | None = None  # Optional extraction function
    metric: str = "weighted_l2"        # Distance metric
    weight: float = 1.0                # Weight in combined confidence
```

### `ActionSchema`

```python
@dataclass
class ActionSchema:
    name: str                          # Schema name (e.g. "move", "stop")
    primitive: str                     # Canonical primitive (see below)
    parameters: dict                   # Parameter name → type description
    preconditions: list                # Predicate list
    effects: list                      # Effect callables
    cost_spec: dict                    # Cost specification
    supported_domains: list            # Domains this schema supports
```

#### Canonical primitives

```python
CANONICAL_PRIMITIVES = frozenset({
    "move", "rotate", "scale", "stop",
    "attach", "detach", "insert", "mode_switch",
})
```

Custom primitives use the `"custom:"` prefix (e.g. `"custom:castle"`).
`validate_action_schema(schema)` rejects unknown primitives.

### `ConflictRule`

```python
@dataclass
class ConflictRule:
    name: str                          # Rule name
    predicate: Any = None              # (world, candidate_a, candidate_b) -> bool
    description: str = ""              # Human-readable description
```

### Optional hooks (defaults are no-ops)

| Hook | Signature | Purpose |
|------|-----------|---------|
| `make_book()` | `() -> ObjectBook` | Build the Object Book with domain concepts |
| `make_world()` | `() -> WorldState` | Build the initial world state |
| `generate_candidates(world, agent_id)` | `(WorldState, str) -> list[dict]` | Generate candidate actions |
| `apply_candidate(world, candidate)` | `(WorldState, dict) -> None` | Apply candidate to Thought Copy |
| `evaluate_candidate(projected, candidate, mode)` | `(WorldState, dict, str) -> dict` | Evaluate constraints/costs |
| `find_at_risk(world)` | `(WorldState) -> str \| None` | Find at-risk object ID |
| `fallback_modes(current_mode)` | `(str) -> list[str]` | Fallback mode order |
| `invoke_fail_safe(world)` | `(WorldState) -> dict` | Invoke domain fail-safe hook |
| `active_agent_ids(world)` | `(Any) -> list[str]` | Agents acting next step |
| `predict_agent_action(world, agent_id)` | `(Any, str) -> dict \| None` | Predict opponent action |
| `is_terminal(world)` | `(Any) -> bool` | Is the world terminal? |
| `constraint_is_hard(constraint, mode)` | `(Any, str) -> bool` | Is constraint hard in this mode? |
| `conflict_is_hard(event, mode)` | `(Any, str) -> bool` | Is conflict hard in this mode? |
| `goal_deadline_exceeded(goal, candidate)` | `(Any, dict) -> bool` | Did goal deadline exceed? |
| `canonical_state(state)` | `(dict) -> Any` | Canonical state representation |

### `CANONICAL_PRIMITIVES`

The engine validates that every `ActionSchema.primitive` is either:
1. One of the canonical primitives: `"move"`, `"rotate"`, `"scale"`, `"stop"`,
   `"attach"`, `"detach"`, `"insert"`, `"mode_switch"`
2. A custom primitive with the `"custom:"` prefix

`validate_action_schema()` raises `ValueError` for unknown primitives.

### `validate_mode`

Checks that every `Mode` record has a non-empty ID matching its dict key,
`allowed_transitions` is a sequence, and all transition targets exist in the
mode graph. Raises `ValueError` on violations.

---

## Dependency map of core modules

```
core/object.py        ← Object record (used by everything)
core/profile.py       ← DomainProfile (single extension point)
core/reader.py        ← PerceptionPlugin (Block 1) → uses Object
core/signature.py     ← feature extraction (Block 1) → standalone
core/tracking.py      ← Tracker (Block 1) → uses Object
core/book.py          ← ObjectBook (Block 2) → uses Object, signature
core/copy.py          ← WorldState, copy_world, ConflictResolver (Block 3)
core/relations.py     ← derive_relations (Block 3) → uses WorldState, Object
core/goal.py          ← Goal, GoalStack (Block 4)
core/constraint.py    ← Constraint + evaluation (Block 4)
core/mode.py          ← Mode + reachable_modes (Block 4)
core/policy.py        ← AgentModel + prediction (Block 4)
core/engine.py        ← ThoughtEngine + DecisionTrace (Block 4) → uses all above
core/memory.py        ← Episode, UnknownBucket, MemorySystem (Block 5)
core/teacher.py       ← compile_rule, teach_instance, deduce_from (Block 5) → uses book, Object
core/generalize.py    ← inductive generalisation (Block 5 extension) → uses book, Object, teacher
core/persistence.py   ← save/load (Block 5) → uses all records
core/errors.py        ← exception hierarchy (used everywhere)
```

The engine imports from all other core modules but never imports a domain.
Domains import only from `core/` and their own `domains/<name>/` package.

## Where to go next
---

## Deep dive: End-to-end trace across all five blocks

Here is exactly what each block produces during one complete chess decision
cycle: white to move `e2-e4` from the starting position.

```
Input FEN: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
```

### Block 1 — Reader output

`ChessReader.read(FEN, {})` produces:

```python
PerceptionResult(
    frame_id="chess_frame",
    timestamp=1734512345.123,
    objects=[
        Object(id="wp_a2", class_name="white_pawn", class_type="object",
               domain_state={"symbol": "P", "color": "white", "square": "a2",
                             "piece_type": "pawn", "has_moved": False},
               actions_allowed=["move"], recognition_confidence=1.0, state="KNOWN"),
        Object(id="wp_b2", class_name="white_pawn", ...),
        ...  # 32 piece objects total
        Object(id="bk_e8", class_name="black_king", ...),
    ],
    degraded=False,
    errors=[],
)
```

### Block 2 — Object Book recognition

`ObjectBook.classify(obj)` for each of the 32 objects:

| Object | class_name | classify result | confidence |
|--------|-----------|-----------------|------------|
| wp_a2 | white_pawn | MATCH (white_pawn concept) | 1.0 |
| wp_b2 | white_pawn | MATCH (white_pawn concept) | 1.0 |
| ... | ... | ... | ... |
| bk_e8 | black_king | MATCH (black_king concept) | 1.0 |

All 32 objects match via symbolic path (exact `class_name` equality). Zero UNKNOWN, zero DISPUTED.

### Block 3 — Thought Copy creation

For each of the 20 legal white first moves, `copy_world()` is called:

```
Thought Copy 1: world_id="chess_0_copy_1", parent_world_id="chess_0"
  ├── Applied: move(e2-e4)
  ├── side_to_move → "black"
  ├── board: pawn now on e4, e2 empty
  └── Constraints evaluated: king_safety OK, no king capture OK

Thought Copy 2: world_id="chess_0_copy_2", parent_world_id="chess_0"
  ├── Applied: move(d2-d4)
  ├── side_to_move → "black"
  ├── board: pawn now on d4, d2 empty
  └── Constraints evaluated: king_safety OK, no king capture OK

... (18 more Thought Copies, one per candidate)
```

The real world (`world_id="chess_0"`) is never mutated.

### Block 4 — Thought Engine nine steps

**Step 1 — Context facts:** No incoming context facts; `thought_world == world`.

**Step 2 — Working memory admission:**
- Ego object `wp_e2` (side to move) — pinned
- Goal-relevant object `bk_e8` (opponent king) — pinned
- Other white pieces admitted by salience
- Black pieces not admitted (low salience, not goal-relevant)
- Result: ~5 objects in working memory (capacity 7)

**Step 3 — Candidate generation:**
`generate_candidates(board, "white", ep=None, cr={...})` produces 20 candidates:
`e2-e4, e2-e3, d2-d4, d2-d3, Nb1-c3, Ng1-f3, c2-c4, c2-c3, ...`

**Step 4 — Associative chaining:** Empty memory (first decision), no activation links.

**Step 5 — Mode traversal:** `reachable_modes({"normal": ...}, "normal", [])` → `["normal"]`.

**Step 6 — Projection** (for each candidate, horizon=2):

```
Candidate: move(e2-e4)
  Thought Copy 1a (my move):
    └─ Apply e2-e4: white pawn e2→e4
    └─ side_to_move → "black"
    └─ Predict black's reply: memory.predict_action("agent_black", state_hash)
       → No prior episodes → fallback → domain default
    └─ Thought Copy 1b (opponent reply):
         └─ Apply black's reply (e.g. Nf6)
         └─ side_to_move → "white"
    └─ Evaluate constraints on Copy 1b:
         c_king_safety: white king on e1 not attacked → OK (hard)
         c_material: no capture → neutral
         c_check_given: white pawn on e4 does not give check → 0.0
         c_piece_safety: e4 not attacked by black → OK

Candidate: move(e2-e3)
  ... similar projection ...
  └─ c_piece_safety: e3 is attacked by black? No → OK
  └─ Cost higher than e2-e4 (less center control)

... (all 20 candidates projected)
```

**Step 7 — Constraint & cost evaluation:**
All 20 candidates pass hard constraints (no move from start leaves king in check).
Soft costs differentiate them: `e2-e4` has lowest cost (center control).

**Step 8 — Selection:**
Sort by `(0, 0.0, 0.120, "move(e2-e4)")` → `move(e2-e4)` selected.

**Step 9 — Trace & episode:**
- `DecisionTrace` emitted with all 20 candidates, selected `move(e2-e4)`
- `Episode` stored in `MemorySystem` with outcome="success"

### Block 5 — Memory storage

`MemorySystem.add_episode(episode)`:
- Episode stored with `world_state_before_hash`, `world_state_after_hash`
- Agent models updated: `agent_white` observed `e2-e4` outcome="success"
- Associative index updated with keys: `("mode", "normal")`, `("outcome", "success")`,
  `("action", "move")`, `("agent", "agent_white")`
- No Unknown Bucket entries (all objects recognized)

---

## Deep dive: `_project_candidate` internals

The projection loop (`ThoughtEngine._project_candidate`, `core/engine.py` line 904)
is the heart of spatiotemporal reasoning. Here is the exact algorithm:

```
_project_candidate(candidate, world, profile, memory, horizon, agent_id, now)
    projected = copy_world(world)                                    # Block 3
    candidate.projection = []                                        # reset

    FOR step IN 1..horizon:
        # --- Record projection step ---
        step_record = {
            "step": step,
            "world_state_hash": state_hash(projected, profile),
            "agent_predictions": {},
            "events": [],
        }

        # --- Apply candidate on first step ---
        IF step == 1:
            profile.apply_candidate(projected, candidate)           # domain hook

        # --- Predict other agents ---
        FOR each active_agent_id IN profile.active_agent_ids(projected):
            IF active_agent_id == agent_id: CONTINUE                # ego doesn't predict self
            predicted = profile.predict_agent_action(projected, active_agent_id)
            IF predicted is not None:
                step_record["agent_predictions"][active_agent_id] = predicted
                profile.apply_candidate(projected, predicted)      # apply opponent's move

        # --- Consult memory at this projected step ---
        memory_keys = build_keys_from_state(projected)
        memories = memory.query_memory(memory_keys, top_k=10)
        candidate.memories_consulted.extend(memories)

        # --- Check terminal ---
        IF profile.is_terminal(projected):
            step_record["events"].append({"type": "terminal_reached"})
            break

        # --- Apply kinematic projection (continuous domains only) ---
        apply_kinematic_projection(projected, world.time_step)

        candidate.projection.append(step_record)
        projected = copy_world(projected)                            # prepare next step

    return candidate, projected
```

### Key details

1. **Candidate applied only on step 1:** The candidate being evaluated is applied once, on the first projection step. Subsequent steps apply predicted opponent actions.

2. **Opponent prediction per step:** At every projected step, every non-ego active agent gets its action predicted via `predict_agent_action`. This creates the multi-agent lookahead.

3. **Memory consultation per step:** At each projected step, the engine queries memory for relevant past episodes. This means the engine "remembers" similar positions while projecting.

4. **Terminal check per step:** If `is_terminal()` returns True at any projected step, projection stops early (the game is over).

5. **World copying between steps:** After each step, `copy_world()` is called again to prepare for the next projection step. This ensures each step's state is independent.

6. **Horizon limit:** The loop runs at most `horizon` times (default 2). With horizon=2: my move → opponent's reply → evaluate.

7. **Budget check:** Before each projection, `budget_exhausted_now()` checks `max_projections` and `budget_ms`. If exceeded, projection stops.

---

## Deep dive: Spread activation math

`AssociativeIndex.query()` (`core/memory.py` line 267) implements spread activation:

### Step 1 — Key scoring

```python
def _key_score(key_type, key_value) -> float:
    # Base score from frequency: how many episodes have this key
    freq = posting_count(key_type, key_value) / total_episodes
    # Base score from recency: how recently was this key seen
    recency = 1.0 / (1.0 + now - last_seen(key_type, key_value))
    return 0.7 * freq + 0.3 * recency
```

### Step 2 — Initial activation

For each query key `(key_type, key_value)`:
- Find all episodes in the posting for that key
- Each episode gets initial activation = `_key_score(key_type, key_value)`

### Step 3 — Spread activation through the graph

The activation graph connects episodes through shared keys:

```
Episode A ──(shares mode="normal")──▶ Episode B
Episode B ──(shares outcome="success")──▶ Episode C
Episode C ──(shares agent="agent_white")──▶ Episode D
```

At each hop:
- Activation decays by `ACTIVATION_DECAY = 0.5`
- Only propagate if activation > `ACTIVATION_THRESHOLD = 0.2`
- Maximum `MAX_HOPS = 3`

```python
def _spread_activation(episodes, initial_activations, hops_remaining):
    if hops_remaining == 0:
        return initial_activations

    next_activations = {}
    for episode_id, activation in initial_activations.items():
        if activation < ACTIVATION_THRESHOLD:
            continue
        # Find all episodes sharing any key with this episode
        neighbors = find_neighbors(episode_id)
        for neighbor_id in neighbors:
            spread = activation * ACTIVATION_DECAY
            if neighbor_id not in next_activations:
                next_activations[neighbor_id] = spread
            else:
                next_activations[neighbor_id] = max(
                    next_activations[neighbor_id], spread
                )

    # Merge with original activations
    merged = {**initial_activations, **next_activations}
    return _spread_activation(episodes, merged, hops_remaining - 1)
```

### Step 4 — Return top-k

Sort all activated episodes by final activation score, return `top_k=10` with their activation paths.

---

## Deep dive: Unknown policy behavior

`UnknownPolicy` (`core/engine.py` line 85) controls how the engine handles unrecognized objects during projection:

```python
@dataclass
class UnknownPolicy:
    mode: str = "cautious"           # strict | cautious | permissive
    inflation_radius: float = 1.0     # spatial radius for threat inflation
    max_unknown_fraction: float = 0.5 # max unknown objects before fail-safe
    on_critical_unknown: str = "fail_safe"  # fail_safe | ask_human | stop
```

### How it works during projection (`_apply_unknown_policy`, `core/engine.py` line 1168)

```
_for each projected world:
    unknown_objects = [obj for obj in projected.objects
                       if obj.state == "UNKNOWN" or obj.recognition_confidence < 0.5]

    unknown_fraction = len(unknown_objects) / total_objects

    IF unknown_fraction > max_unknown_fraction:
        candidate.feasible = False
        candidate.rejection_reason = "too many unknown objects"
        RETURN

    FOR each unknown_object:
        IF mode == "strict":
            # Treat unknown as maximally threatening
            unknown_object.threat_level = 1.0
            candidate.cost += inflation_radius * 0.5
        ELIF mode == "cautious":
            # Moderate threat inflation
            unknown_object.threat_level = 0.5
            candidate.cost += inflation_radius * 0.25
        ELIF mode == "permissive":
            # Low threat inflation
            unknown_object.threat_level = 0.1
            candidate.cost += inflation_radius * 0.1

    IF any unknown_object.threat_level >= 1.0 AND on_critical_unknown == "fail_safe":
        candidate.feasible = False
        candidate.rejection_reason = "critical unknown object"
```

### Mode comparison

| Mode | threat_level for unknown | cost addition | Critical unknown behavior |
|------|------------------------|---------------|--------------------------|
| `strict` | 1.0 | `inflation_radius × 0.5` | Fail-safe if any unknown has threat ≥ 1.0 |
| `cautious` | 0.5 | `inflation_radius × 0.25` | Fail-safe if any unknown has threat ≥ 1.0 |
| `permissive` | 0.1 | `inflation_radius × 0.1` | Fail-safe if any unknown has threat ≥ 1.0 |

### Example: AV domain

```
Scenario: ego vehicle approaches an unrecognized object on the road

Objects: ego_vehicle (KNOWN), pedestrian_1 (KNOWN), blob_1 (UNKNOWN)

UnknownPolicy(mode="strict", inflation_radius=2.0, ...):
  → blob_1.threat_level = 1.0
  → candidate.cost += 2.0 × 0.5 = 1.0 (very high cost)
  → If blob_1 is in the path, candidate likely rejected

UnknownPolicy(mode="permissive", inflation_radius=0.5, ...):
  → blob_1.threat_level = 0.1
  → candidate.cost += 0.5 × 0.1 = 0.05 (negligible cost)
  → Candidate likely accepted
```

---

## Deep dive: `derive_relations` built-in predicates

`CORE_RELATIONS` in `core/relations.py` defines the built-in relation predicates:

### `same_agent(world, a, b)`

```python
def _same_agent(world, a, b):
    """Two objects share the same agent_id."""
    return (a.agent_id is not None
            a.agent_id == b.agent_id and
            a is not b)
```

Returns `True` when objects `a` and `b` are controlled by the same agent. Used in chess (all white pieces share `agent_white`), AV (all vehicles controlled by `agent_ego`), etc.

### `attached_to(world, a, b)`

```python
def _attached_to(world, a, b):
    """Object a is attached to object b."""
    return b.id in a.attachments
```

Returns `True` when object `a` has `b.id` in its `attachments` list. Used for physical assemblies (e.g. a trailer attached to a truck).

### Custom profile relations

Domains can extend `CORE_RELATIONS` via `DomainProfile.relation_vocabulary`:

```python
# Example: chess "attacks" relation
profile.relation_vocabulary["attacks"] = lambda world, a, b: \
    is_square_attacked(board, b.domain_state["square"], a.domain_state["color"])
```

This would let the engine query "which objects does the white queen attack?" via `derive_relations`.

---

## Deep dive: DecisionTrace field semantics

Every field in `DecisionTrace` (`core/engine.py` line 326) and when it is populated:

| Field | Populated when | Example value |
|-------|---------------|---------------|
| `trace_id` | Always | `"trace_0"` |
| `timestamp` | Always | `1734512345.123` |
| `domain` | Always | `"chess"` |
| `snapshot_id` | Always | `"chess_0:a3f7c2"` |
| `world_state_hash` | Always | `"a3f7c2..."` |
| `mode` | Always (start mode) | `"normal"` |
| `final_mode` | If mode changed | `"normal"` |
| `goal_summary` | Always | `["checkmate the opponent"]` |
| `working_memory` | Always | `["wp_e2", "wp_d2", "bk_e8", ...]` |
| `activation_chain` | If memory has episodes | `[{episode_id, score, path}, ...]` |
| `candidates` | Always | `[Candidate.to_trace(), ...]` |
| `selected` | If feasible candidate found | `"move(e2-e4)"` |
| `selection_key` | If selected | `(0, 0.0, 0.12, "move(e2-e4)")` |
| `reason` | Always | `"lowest cost among feasible candidates"` |
| `context_injections` | If context facts applied | `["traffic_light_change"]` |
| `constraints_overridden` | If constraints overridden | `[]` |
| `mode_switches` | If mode changed | `[{from: "normal", to: "cautious"}, ...]` |
| `unknown_objects` | If any unknowns | `["obj_0042"]` |
| `unknown_policy_applied` | If unknown policy triggered | `"cautious"` |
| `budget` | Always | `{"projections": 20, "elapsed_ms": 4.1, "exhausted": False}` |
| `fail_safe` | If fail-safe invoked | `{"invoked": True, "hook": "game_over", "result": "checkmate"}` |
| `discrepancy_ids` | If discrepancies logged | `["disc_000001"]` |
| `weights` | Always | `{"salience": {...}, "cost": {...}}` |
| `plugin_versions` | If readers used | `{"chess_reader": "1.0"}` |
| `configuration_hash` | Always | `"f4a2b1..."` |
| `candidate_generation` | Always | `{"total": 20, "pruned": 0, "cap": 64}` |
| `mode_attempts` | If multiple modes tried | `[{"mode": "normal", "candidates": 20, "feasible": 20}, ...]` |
| `context_injection_details` | If context facts applied | `[{fact_id, objects_touched}, ...]` |
| `intentions` | If policy predictions made | `[{"agent_id": "agent_black", "intent": "Nf6", "confidence": 0.8}]` |
| `abandoned_modes` | If modes abandoned | `[]` |
| `budget_exhausted` | If budget ran out | `False` |
| `induction` | Always | `{"enabled": True, "inductions_done": 1, "records": [...], ...}` |

---


- `03_core_reference.md` — exact class/function signatures for every `core/`
  module.
- `04_building_a_domain.md` — step-by-step guide to writing a new domain.
- `05_chess_example.md` / `06_maze_example.md` / `07_terrain_example.md` —
  worked walkthroughs.
- `08_glossary.md` — plain-English definitions.

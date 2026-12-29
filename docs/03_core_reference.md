> Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
> This program is free software: you can redistribute it and/or modify
> it under the terms of the GNU General Public License as published by
> the Free Software Foundation, either version 3 of the License, or
> (at your option) any later version.
# 03 — Core Reference

This is the module-by-module API reference for `core/`, written for beginners.
Each section covers one module: what it does, the key classes and functions,
and a tiny example. Full signatures are shown exactly as they appear in the
source.

Universal conventions:
- All modules live under `core/`.
- Universal hardening bounds (max sizes, clamped values) appear at the top of
  each module and are noted where relevant.
- `Object`, `WorldState`, `DomainProfile`, `Goal`, `Constraint`, `Mode`,
  `Concept`, `MatchResult`, `Candidate`, `DecisionTrace`, `Episode` are the
  core records you will pass around.

---

## core/object.py — The Object record

### What it does

Defines `Object`, the universal record that carries everything ANYA knows
about one entity in the world. Every reader produces `Object` records; every
block reads or writes fields on `Object`.

### Key class: `Object`

```python
@dataclass
class Object:
    id: str
    class_name: str = "UNKNOWN"          # e.g. "white_pawn", "wall", "vehicle"
    class_type: str = "object"            # object | agent | context_fact | hazard

    domain_state: dict = field(default_factory=dict)
    # Domain payload: symbol, color, square, speed, position, etc.

    previous_id: str | None = None
    agent_id: str | None = None           # which agent controls this object

    signature: dict[str, list[float] | None] = field(default_factory=dict)
    signature_valid: dict[str, bool] = field(default_factory=dict)
    # Visual channels: shape, movement, acceleration (+ validity mask)

    space: dict[str, Any] | None = None   # e.g. {"position": [x, y]}
    kinematics: dict[str, Any] | None = None  # e.g. {"velocity": [vx, vy]}
    material: dict[str, Any] | None = None

    relations: dict[str, Any] = field(default_factory=dict)
    actions_allowed: list[str] = field(default_factory=list)
    salience: float = 0.0
    recognition_confidence: float = 1.0
    state: str = "KNOWN"                  # KNOWN | UNKNOWN | DISPUTED | LOST

    intentions: list[dict] = field(default_factory=list)
    memory_links: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    attachments: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    last_accessed: float = 0.0

    # Hardening fields (real-world / physical domains):
    semantic_class: str | None = None     # e.g. "pedestrian", "vehicle", "obstacle"
    affordances: list[str] = field(default_factory=list)  # e.g. "can_move"
    threat_level: float = 0.0             # 0.0 harmless .. 1.0 critical
    predictability: float = 1.0           # 1.0 predictable .. 0.0 erratic

    # Spatiotemporal generalisation support:
    supertype: str | None = None          # shared abstract type (e.g. "rigid_body", "object")
    trajectory: list[dict] = field(default_factory=list)  # time-ordered (t, space, kinematics) snapshots
```

### Field-by-field

| Field | Meaning |
|-------|---------|
| `id` | Unique object identifier. Empty → `"unnamed_object"`. Max length `MAX_OBJECT_ID_LENGTH = 256`. |
| `class_name` | What kind of object this is (e.g. `"white_pawn"`, `"wall"`). Used for symbolic matching. |
| `class_type` | `"object"`, `"agent"`, `"context_fact"`, or `"hazard"`. |
| `domain_state` | Domain-specific dict (symbol, color, square, position, ...). Max keys `MAX_DOMAIN_STATE_KEYS = 4096`. |
| `previous_id` | Prior id if the object was re-identified (tracking). |
| `agent_id` | Which agent controls this object, if any. |
| `signature` | Named visual channels (shape, movement, acceleration). Max channels `MAX_SIGNATURE_CHANNELS_PER_OBJECT = 256`. |
| `signature_valid` | Validity mask for each signature channel. |
| `space` | Spatial payload (e.g. `{"position": [x, y]}`). |
| `kinematics` | Motion payload (e.g. `{"velocity": [vx, vy]}`). |
| `material` | Material payload. |
| `relations` | Derived relations (filled by `derive_relations`). Max entries `MAX_RELATIONS_PER_OBJECT = 4096`. |
| `actions_allowed` | Actions this object may take. Max entries `MAX_ACTIONS_ALLOWED = 256`. |
| `salience` | Importance score for working-memory admission. |
| `recognition_confidence` | Confidence from recognition (0.0–1.0). |
| `state` | `"KNOWN"`, `"UNKNOWN"`, `"DISPUTED"`, or `"LOST"`. |
| `intentions` | Predicted intentions. Max entries `MAX_INTENTIONS_PER_OBJECT = 256`. |
| `memory_links` | Links to memory episodes. Max entries `MAX_MEMORY_LINKS = 4096`. |
| `constraints` | Constraint ids applying to this object. Max entries `MAX_CONSTRAINTS_PER_OBJECT = 256`. |
| `attachments` | Attachment ids. Max entries `MAX_ATTACHMENTS_PER_OBJECT = 256`. |
| `metadata` | Extra key/value data. Max keys `MAX_METADATA_KEYS = 4096`. |
| `last_accessed` | Timestamp of last working-memory access. |
| `semantic_class` | Semantic class (e.g. `"pedestrian"`). |
| `affordances` | Capabilities (e.g. `"can_move"`, `"can_collide"`). Max entries `MAX_AFFORDANCES_PER_OBJECT = 64`. |
| `threat_level` | 0.0 harmless … 1.0 critical (clamped). |
| `predictability` | 1.0 predictable … 0.0 erratic (clamped). |
| `supertype` | Shared abstract type for inductive generalisation (e.g. `"rigid_body"`, `"object"`). Used to generalise class names across instances. |
| `trajectory` | Time-ordered list of `(t, space, kinematics)` snapshots observed for this object. Capped at `MAX_TRAJECTORY_POINTS = 1024`. |

`__post_init__` clamps collection sizes and clamps `threat_level` /
`predictability` to `[0, 1]`.

### Example

```python
from core.object import Object

pawn = Object(
    id="wp_a2",
    class_name="white_pawn",
    class_type="object",
    domain_state={"symbol": "P", "color": "white", "square": "a2"},
    actions_allowed=["move"],
    recognition_confidence=1.0,
    state="KNOWN",
)
```

---

## core/reader.py — Block 1: Reader plugin contract

### What it does

Defines the perception plugin contract and a registry that validates plugins,
tracks them, and counts failures. This is the entry point for all raw input.

### Key classes

```python
@dataclass
class PerceptionResult:
    frame_id: str
    timestamp: float
    objects: list[Object]
    degraded: bool = False
    errors: list[str] = field(default_factory=list)

class PerceptionPlugin(ABC):
    name: str
    version: str
    modalities: list[str]
    supported_domains: list[str]

    @abstractmethod
    def read(self, raw_input, context: dict) -> PerceptionResult:
        """Convert raw input into new objects without mutating world or book."""
```

### ReaderRegistry

```python
class ReaderRegistry:
    REQUIRED_ATTRIBUTES = ("name", "version", "modalities", "supported_domains")

    def __init__(self) -> None
    def register(self, plugin: PerceptionPlugin) -> None
    def select(self, domain: str, modality: str | None = None) -> PerceptionPlugin | None
    def read(self, ...) -> PerceptionResult
    def _record_failure(self, plugin_name: str, message: str) -> None
```

`ReaderRegistry` validates plugins against `REQUIRED_ATTRIBUTES`, tracks them,
counts consecutive failures, and raises `FailSafeRequired` (Section 9.9)
after three consecutive degraded/failed frames. A failed plugin is disabled
for the session. Universal bounds: `MAX_FAILURE_LOG = 10000`,
`MAX_PLUGINS = 256`.

### Example (chess reader)

```python
from domains.chess.reader import ChessReader

reader = ChessReader()
result = reader.read("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", {})
# result.objects -> one Object per piece
# result.errors -> any parsing errors
# result.degraded -> whether the read was degraded
```

The chess reader produces one `Object` per piece with `class_name` like
`"white_P"` or `"black_K"` and `domain_state` containing `symbol`,
`color`, `square`, `piece_type`, `has_moved`, and `position`.

---

## core/signature.py — Block 1: Signatures, extraction, hashes

### What it does

Classical feature extraction from contours and trajectories, plus
content-addressed hashing. No neural networks, no embeddings.

### Key functions

```python
def build_visual_signature(
    contour: Sequence[Sequence[float]] | None = None,
    trajectory: Sequence[Sequence[float]] | None = None,
) -> tuple[dict[str, list[float] | None], dict[str, bool]]
```

Extracts `shape` (41 values), `movement` (52 values), `acceleration` (20
values) channels and a validity mask:

| Channel | Length | Source | What it captures |
|---------|--------|--------|------------------|
| shape | 41 | closed contour | Fourier descriptors (16), Hu moments (7), curvature histogram (16), aspect ratio, fill ratio |
| movement | 52 | trajectory | Normalized path, velocity profile (8 segments), curvature profile (8 segments), endpoint cosines (4) |
| acceleration | 20 | trajectory | Binned acceleration means |

Returns `(signature_dict, validity_dict)`. `shape` is valid only when a
contour is provided; `movement`/`acceleration` only when a trajectory is
provided.

```python
def combined_confidence(obj_sig, obj_valid, tmpl_sig, tmpl_valid,
                        weights, distance_threshold) -> float
```

Weighted-L2 combined confidence over valid channels (Section 11.5). Returns
0.0 if no channel is valid.

```python
def state_hash(world, profile=None) -> str
def action_hash(...) -> str
```

Canonical, content-addressed hashes of a world state and an action (Section
11.6). Used for snapshots, cache keys, and change detection. `WorldState`
deduction records are derived observations and are excluded from `state_hash()`.

### SignatureChannel (`core/profile.py`)

```python
@dataclass(frozen=True)
class SignatureChannel:
    name: str
    length: int
    extractor: Callable[..., Any] | None = None
    metric: str = "weighted_l2"
    weight: float = 1.0
```

`MAX_SIGNATURE_CHANNELS = 256` per profile.

### Example (terrain)

```python
from core.signature import build_visual_signature

contour = [(0, 0), (1, 0), (2, 1), (3, 5), (4, 9), (5, 5), (6, 1), (7, 0), ...]
signature, valid = build_visual_signature(contour=contour)
# signature == {"shape": [41 floats], "movement": None, "acceleration": None}
# valid == {"shape": True, "movement": False, "acceleration": False}
```

---

## core/book.py — Block 2: Object Book

### What it does

Holds `Concept` records and classifies `Object` records against them. This is
the recognition layer: given an object, what concept does it match?

### Key classes

```python
@dataclass
class Concept:
    name: str
    version: int = 1
    status: str = "active"          # active | provisional | disputed | retired
    source: str = "human_taught"    # human_taught | composed
    class_type: str = "object"      # object | agent | context_fact | hazard

    signature_templates: dict = field(default_factory=dict)
    signature_valid: dict = field(default_factory=dict)
    signature_weights: dict = field(default_factory=dict)
    distance_threshold: float = 0.3
    min_confidence: float = 0.5

    properties: dict = field(default_factory=dict)
    allowed_actions: list = field(default_factory=list)
    human_rule: str | None = None
    recognizer_spec: dict | None = None
    behavioral_signature: dict = field(default_factory=dict)
    behavioral_weight: float = 0.0
    affordance_match: list = field(default_factory=list)
    valid_until: float | None = None
    match_count: int = 0
    dispute_count: int = 0
    rejection_count: int = 0

    # Inductive generalisation fields:
    supertype: str | None = None              # shared abstract type this concept applies to
    subtypes: list[str] = field(default_factory=list)  # concrete class names induced from
    object_slots: int = 1                     # number of object variables bound (e.g. 2 for obj_1 hits obj_2)
    temporal_horizon: int = 1                 # projection steps the concept spans (1 = static)
    generalized_from: list[str] = field(default_factory=list)  # object IDs this was induced from
    proposed_by: str = "human"                # "human" | "induction" | "composition"
    layer_index: int = 0                      # 0 = human rule, 1+ = deduced layers
    parent_concept: str | None = None         # name of parent concept this layer derives from
    concept_chain: list[str] = field(default_factory=list)  # full lineage from human root
    layer: str = "human"                      # "human" | "deduced" | "composed"
```

```python
@dataclass
class MatchResult:
    status: str          # MATCH | UNKNOWN | DISPUTED
    concept: Concept | None = None
    confidence: float = 0.0
    alternatives: list[tuple[str, float]] = field(default_factory=list)
    candidates: list[tuple[str, float]] = field(default_factory=list)
    provisional: bool = False
```

```python
class ObjectBook:
    def __init__(self, concepts: list[Concept] | None = None)
    def add(self, concept: Concept) -> None
    def active_concepts(self) -> list[Concept]
    def classify(self, obj: Object) -> MatchResult
```

### How `classify` works (Section 6.3)

1. Skip concepts whose `status` is not `active` or `provisional`, or that are
   expired (`valid_until` has passed).
2. For each remaining concept, compute combined confidence:
   - **Symbolic path** — exact `obj.class_name == concept.name` → confidence
     1.0.
   - **Signature path** — if the concept has signature templates with at least
     one valid channel, compute weighted-L2 combined confidence between the
     object's signature and the templates. If no signature channel is valid,
     confidence is 0.0. If the concept also has a predicate rule and it fails,
     confidence drops to 0.0.
   - **Predicate path** — if the concept has a `human_rule` or
     `recognizer_spec` but no templates, evaluate the rule; if it fails,
     confidence is 0.0.
   - **Behavioral fallback** — if nothing else matches but the object has
     affordances/behavior matching the concept's `behavioral_signature` and
     `affordance_match`, compute an overlap-based confidence.
3. Keep candidates with `confidence >= min_confidence`.
4. Sort: confidence desc, specificity desc (properties + valid channels +
   rule presence), concept name asc.
5. If none → `UNKNOWN`. If top two within 0.05 confidence → `DISPUTED` (both
   concepts record a dispute). Else → `MATCH` (top concept records a match).

### Concept lifecycle

- `status`: `active`, `provisional`, `disputed`, `retired`.
- `source`: `human_taught`, `composed`.
- `record_version(...)` — append a full snapshot and increment the version.
- `restore(...)` — restore a previous snapshot.
- `is_expired(now)` — True if `valid_until` is set and has passed.
- `record_match()` / `record_dispute()` / `record_rejection()` — diagnostics.

### Example

```python
from core.book import ObjectBook, Concept

book = ObjectBook()
concept = Concept(
    name="white_pawn",
    class_type="object",
    properties={"symbol": "P", "color": "white"},
    allowed_actions=["move"],
    min_confidence=0.5,
)
book.add(concept)

obj = Object(id="wp_a2", class_name="white_pawn",
             domain_state={"symbol": "P", "color": "white", "square": "a2"})
result = book.classify(obj)
# result.status == "MATCH"
# result.concept.name == "white_pawn"
# result.confidence == 1.0   (symbolic path)
```

---

## core/copy.py — Block 3: Thought Copy & conflict resolver

### What it does

Deep-copies the world (`copy_world`) so candidate actions can be projected
without mutating reality, and hosts the `ConflictResolver` for detecting
conflicts between projected actions and world state.

### Key classes

```python
@dataclass
class WorldState:
    world_id: str
    step: int
    time_step: float
    domain: str
    time_model: str      # discrete | continuous | event
    mode: str
    objects: dict[str, Any]
    parent_world_id: str | None = None
    timestamp: float = 0.0
    agents: dict = field(default_factory=dict)
    context: dict = field(default_factory=dict)
    goals: list = field(default_factory=list)
    constraints: list = field(default_factory=list)
    attachments: dict = field(default_factory=dict)
    deductions: list = field(default_factory=list)
```

`deductions` holds Thought-Copy deduction records produced when
`EngineConfig.enable_thought_deductions=True`. Records are deep-copied with the
world by `copy_world()`, round-trip through `save_world()`/`load_world()`, and
are intentionally excluded from `state_hash()` because they are derived
observations rather than world-state identity.

```python
def copy_world(world: WorldState,
               new_world_id: str | None = None) -> WorldState
```

Returns an independent deep copy with a new `world_id` and `parent_world_id`
set to the original's `world_id`. The original is never mutated.

### Conflict resolver

```python
@dataclass
class ConflictEvent:
    rule: str
    reason: str
    objects: list[str]
    values: dict[str, Any]
    severity: str   # hard | soft
    projected_world_id: str | None = None

@dataclass
class ConflictResolution:
    feasible: bool
    conflicts: list[ConflictEvent]
    confidence_penalty: float = 0.0

class ConflictResolver:
    def __init__(self) -> None
    def register_rule(self, name: str, predicate: Any) -> None
    def register_handler(self, name: str, handler: Any) -> None
    def resolve(self, world: WorldState, candidate: dict[str, Any],
                agent_id: str | None = None) -> ConflictResolution
```

The resolver is domain-neutral: each domain registers its own conflict
predicates via `DomainProfile.conflict_rules`. The core contains no built-in
conflict rules. Hardening caps objects per world copy
(`MAX_OBJECTS_PER_WORLD = 100000`) and conflict rules
(`MAX_CONFLICT_RULES = 4096`).

---

## core/relations.py — Block 3: Derived relations

### What it does

Computes derived relations between objects, returning
`{object_id: {relation_name: [target_id, ...]}}`, and refreshes each
object's `relations` field.

### Key function

```python
def derive_relations(world: WorldState,
                     profile: DomainProfile | None = None
                     ) -> dict[str, dict[str, list[str]]]
```

Built-in relations (from `CORE_RELATIONS`) include things like `same_agent`
and `attached_to`. Profile predicates (`profile.relation_vocabulary`)
extend or override. Results are deterministically sorted. Hardening caps
object count for relation derivation and relation targets per object.

---

## core/engine.py — Block 4: Thought Engine

### What it does

The full decision cycle: `ThoughtEngine.decide(world, profile) -> dict`
returns a `DecisionTrace`. Nine steps per cycle.

### Key classes

**`Candidate`**

```python
@dataclass
class Candidate:
    action_id: str
    schema: str
    parameters: dict
    agent_id: str
    feasible: bool = True
    rejection_reason: str | None = None
    collision_events: list[dict] = field(default_factory=list)
    constraints: list[dict] = field(default_factory=list)
    total_violation: float = 0.0
    raw_violation: float = 0.0
    cost: float = 0.0
    cost_breakdown: dict[str, float] = field(default_factory=dict)
    recognition_confidence: float = 1.0
    feasibility_confidence: float = 1.0
    projection_confidence: float = 1.0
    projection: list[dict] = field(default_factory=list)
    memories_consulted: list[str] = field(default_factory=list)
    unknown_objects: list[str] = field(default_factory=list)
    context_changed: bool = False
    stale: bool = False
    revalidated: bool = False
    final_world: Any = field(default=None, repr=False, compare=False)

    def sort_key(self) -> tuple   # (feasible first, violation, cost, action_id)
    def to_trace(self) -> dict
```

**`DecisionTrace`**

```python
@dataclass
class DecisionTrace:
    trace_id: str
    timestamp: float
    domain: str
    snapshot_id: str
    world_state_hash: str
    mode: str
    goal_summary: list[str] = field(default_factory=list)
    working_memory: list[str] = field(default_factory=list)
    activation_chain: list[dict] = field(default_factory=list)
    candidates: list[dict] = field(default_factory=list)
    selected: str | None = None
    selection_key: tuple | None = None
    reason: str = ""
    context_injections: list[str] = field(default_factory=list)
    constraints_overridden: list[str] = field(default_factory=list)
    mode_switches: list[dict] = field(default_factory=list)
    unknown_objects: list[str] = field(default_factory=list)
    unknown_policy_applied: str | None = None
    budget: dict[str, Any] = field(default_factory=dict)
    fail_safe: dict[str, Any] = field(default_factory=dict)
    discrepancy_ids: list[str] = field(default_factory=list)
    weights: dict[str, Any] = field(default_factory=dict)
    plugin_versions: dict[str, Any] = field(default_factory=dict)
    final_mode: str = ""
    working_memory_details: dict = field(default_factory=dict)
    candidate_generation: dict = field(default_factory=dict)
    mode_attempts: list[dict] = field(default_factory=list)
    context_injection_details: list[dict] = field(default_factory=list)
    intentions: list[dict] = field(default_factory=list)
    abandoned_modes: list[str] = field(default_factory=list)
    configuration_hash: str = ""
    budget_exhausted: bool = False
    induction: dict[str, Any] = field(default_factory=dict)
    # enabled, inductions_done, max_layers, budget_ms, elapsed_ms,
    # budget_exhausted, records, discrepancy_ids

    def to_dict(self) -> dict
```

**`EngineConfig`**

```python
class EngineConfig:
    def __init__(self,
                 abandonment_threshold=0.8,
                 max_projections=1000,
                 working_memory_capacity=7,
                 candidate_cap=64,
                 horizon=2,
                 beam_width=4,
                 budget_ms=None,
                 salience_weights=None,
                 cost_weights=None,
                 unknown_policy=None,
                 enable_inductive_generalisation=False,
                 max_induction_layers=3,
                 induction_budget_ms=None,
                 enable_thought_deductions=False,
                 max_deduction_passes=2,
                 max_deduction_layers=3,
                 max_deduction_bindings=256,
                 include_provisional_deductions=True,
                 enable_auto_composition=False,
                 max_auto_compositions=8)
```

`enable_inductive_generalisation` opts into runtime induction during agent
interaction (Block 5 extension). `max_induction_layers` caps the induced
layer index (`0` disables runtime induction); `induction_budget_ms` is the
per-decision wall-clock budget for all runtime inductions combined.

`enable_thought_deductions` opts into bidirectional world ↔ deduction passes
inside each Thought Copy (`WorldState.deductions`). `max_deduction_passes`
caps synchronous deduction-to-world passes per projection step;
`max_deduction_layers` caps `evaluate_concept_chain()` depth;
`max_deduction_bindings` caps binding permutations per concept per pass
(default `256`; `0` means unlimited), with truncation reported through
`deduction_binding_truncated` step events and
`DecisionTrace["deductions"]["bindings_truncated"]`;
`include_provisional_deductions` records `provisional` matches as read-only
observations (only `active` concepts invoke `profile.apply_deduction_effect()`).
Only `active` and `provisional` concepts are evaluated; `disputed` and
`retired` concepts are skipped. `enable_auto_composition` (bounded by
`max_auto_compositions`) proposes `provisional` `AND` composed concepts from
co-occurring shared-object matches on the decision trace; during projection the
proposals are trace-only (with a serializable `definition`) and never mutate
the shared `ObjectBook`.

**`UnknownPolicy`**

```python
@dataclass
class UnknownPolicy:
    mode: str = "cautious"           # strict | cautious | permissive
    inflation_radius: float = 1.0
    max_unknown_fraction: float = 0.5
    on_critical_unknown: str = "fail_safe"  # fail_safe | ask_human | stop

    def to_dict(self) -> dict
```

**`ThoughtEngine`**

```python
class ThoughtEngine:
    def __init__(self, profile: DomainProfile, memory: MemorySystem,
                 config: EngineConfig | None = None,
                 resolver: ConflictResolver | None = None,
                 book: Any = None)
    def decide(self, world: WorldState,
               profile: DomainProfile | None = None,
               trace_id: str = "trace_0",
               context_facts: Any = None) -> dict
```

`book` is the optional `ObjectBook` used when runtime induction is enabled;
when omitted, the engine performs no runtime induction. The trace includes an
`induction` summary (see `DecisionTrace`).

Constants: `WORKING_MEMORY_CAPACITY = 7`, `CANDIDATE_CAP = 64`,
`ACTIVATION_DECAY = 0.5`, `MAX_HOPS = 3`,
`DEFAULT_ABANDONMENT_THRESHOLD = 0.8`, `DEFAULT_MAX_PROJECTIONS = 1000`.

### The nine-step decision cycle

1. **Context facts** — Apply incoming context facts on a Thought Copy only.
2. **Working memory admission** — Admit objects by salience (capacity 7; ego
   and goal-relevant objects pinned).
3. **Candidate generation** — Domain's `generate_candidates`; static
   precondition pruning; cap 64.
4. **Associative chaining** — Spread activation through memory index
   (decay 0.5, max 3 hops).
5. **Mode traversal** — Walk mode graph from current mode; try fallbacks.
6. **Projection** — Per candidate on a Thought Copy; predict other agents via
   policy hooks; consult memory at each projected step.
7. **Constraint & cost evaluation** — Hard constraints filter; soft add cost.
   Conflict events and unknown policy applied.
8. **Selection** — Lexicographic: feasibility, total violation, cost, action_id.
9. **Trace & episode** — Emit `DecisionTrace`; store `Episode` in memory.

If no feasible candidate exists in any mode and budget not exhausted, invoke
the domain's fail-safe hook (e.g. chess `game_over`, maze
`freeze_at_position`, AV `controlled_stop`).

### Candidate ranking

Sorted by `(0 if feasible else 1, round(total_violation, 6),
round(cost, 6), action_id)` — lower is better.

---

## core/goal.py — Block 4: Goals

### What it does

`Goal` records and a `GoalStack` that ranks active goals. Goals rank feasible
candidates and drive mode/trace summaries; they never override a hard
constraint (Section 13.6).

### Key classes

```python
@dataclass
class Goal:
    id: str
    description: str
    predicate: Any = None
    priority: float = 0.0
    deadline: float | None = None
    parent_goal: str | None = None
    mode: str = ""
    status: str = "active"     # active | satisfied | abandoned | failed
    created_by: str = "domain"  # human | context | engine
    created_at: float = 0.0
    success_condition: str = ""
    failure_condition: str | None = None
```

```python
class GoalStack:
    def __init__(self, goals=None) -> None
    def active(self) -> list          # sorted by priority desc
    def top(self) -> Any | None
    def summary(self) -> list[str]
    def push(self, goal) -> None
    def decompose(self, parent_id, children, mode=None, _depth=0) -> list
    def mark(self, goal_id, status) -> Any | None
    def evaluate_predicates(self, world) -> list
```

`MAX_GOALS = 1024`, `MAX_DECOMPOSITION_DEPTH = 32`.

### Goal ordering (`goal_sort_key`)

```
(-priority, deadline is None, deadline, created_at, id)
```
Higher priority first; goals with no deadline sort before those with one.

---

## core/constraint.py — Block 4: Constraints

### What it does

`Constraint` records (deterministic predicate, violation in [0, 1]) plus
evaluation and aggregation. Hard violations filter candidates; soft
violations add weighted cost.

### Key class: `Constraint`

```python
@dataclass
class Constraint:
    id: str
    category: str              # physical | contextual | personal (domain-defined)
    scope: str = "global"      # object | route | action | global
    predicate: Any = None      # (projected_world, candidate) -> violation
    weight: float = 1.0
    hard: bool = True
    enabled: bool = True
    source: str = "domain"
    description: str = ""
    applies_to: list = field(default_factory=list)
    created_at: float = 0.0
    version: int = 1
```

`MAX_CONSTRAINT_RECORDS = 10000`, `MAX_PRECEDENCE_CATEGORIES = 256`.

### Key functions

```python
def resolve_violation(raw) -> tuple[float, str]
    # Normalize predicate result to (violation in [0,1], detail).
    # Accepts float/int, bool, (violation, detail) tuple, or dict.

def evaluate_constraint(constraint, projected_world, candidate, mode,
                        profile=None) -> dict
    # Evaluate one constraint; return trace record.
    # Predicate exceptions surface as hard failures (violation=1.0).

def aggregate_violations(...)   # weighted normalization
def constraint_applies(constraint, candidate, mode) -> bool
def constraint_is_enabled(constraint) -> bool
def precedence_order(...)       # apply category precedence
```

Hard constraints are filtered before goals and soft penalties (Sections 14.3,
14.5).

---

## core/mode.py — Block 4: Modes and mode graph

### What it does

`Mode` records and deterministic mode-graph traversal. A mode is a regime a
domain operates in (normal, explore, cautious, emergency_stop, recovery).

### Key class: `Mode`

```python
@dataclass
class Mode:
    id: str
    domain: str
    active_object_classes: list = field(default_factory=list)
    action_schemas: list = field(default_factory=list)
    constraints: list = field(default_factory=list)
    entry_conditions: list = field(default_factory=list)
    exit_conditions: list = field(default_factory=list)
    fail_safe: str = ""
    allowed_transitions: list = field(default_factory=list)
```

`MAX_MODES = 4096`, `MAX_TRANSITIONS_PER_MODE = 256`,
`MAX_REACHABLE_MODES = 1024`.

### Key functions

```python
def validate_mode(mode) -> None
def mode_graph(modes) -> dict          # validate + return mode table
def reachable_modes(modes, current_mode, fallback=None) -> list[str]
    # BFS from current_mode through allowed_transitions,
    # falling back to profile fallback order.
def mode_constraint_ids(modes, mode) -> list[str]
```

### Example: chess modes

Chess is single-mode: `normal`, `allowed_transitions=[]`. If no legal move
exists, `game_over` fail-safe is invoked.

### Example: AV modes

AV has `normal`, `cautious`, `emergency_stop` with transitions between them.

---

## core/policy.py — Block 4: Agent policy

### What it does

Classical, auditable prediction of other agents' actions. No learned weights,
embeddings, or gradients.

### Key classes

```python
@dataclass
class AgentObservation:
    state_hash: str
    action: str
    outcome: str
    timestamp: float = 0.0
    pattern_key: str | None = None

@dataclass
class StrategyShift:
    old_pattern: str
    new_pattern: str
    episode_id: str
    timestamp: float

@dataclass
class AgentModel:
    agent_id: str
    kind: str              # ego | opponent
    ...
    def predict(self, state_hash, step=None, fallback=None,
                fallback_predictor=None, pattern_key=None) -> str | None
```

### How prediction works (Section 8.5)

1. **Exact pattern** — most frequent action for this state hash, confidence
   = count / total.
2. **Optional near pattern** — nearest key within limit (profile-supplied
   metric), confidence multiplied by 0.8.
3. **Fallback** — most frequent overall action or a supplied predictor.
4. **Exploration** — fallback while `step < exploration_until`.

Two consecutive prediction mistakes log a `StrategyShift` and enter a short
exploration window.

### Bounds

`MAX_OBSERVATIONS = 10000`, `MAX_PATTERN_TABLE_ENTRIES = 5000`,
`MAX_STRATEGY_SHIFTS = 1000`, `MAX_NEAREST_SCAN = 2000`.

```python
def derive_intentions(...)   # derive intentions from observations

---

## core/memory.py — Block 5: Memory system

### What it does

Episodes, associative index, agent/self models, and Unknown Bucket. Tied
together by `MemorySystem`.

### Key class: `Episode`

```python
@dataclass
class Episode:
    id: str
    schema_version: int = 1
    timestamp: float = 0.0
    domain: str = ""
    mode: str = ""
    world_state_before_hash: str = ""
    world_state_after_hash: str = ""
    object_snapshot: list = field(default_factory=list)
    thought_chain: list = field(default_factory=list)
    agent_observations: list = field(default_factory=list)
    self_actions: list = field(default_factory=list)
    context_tags: list = field(default_factory=list)
    outcome: str = "no_op"     # success | failure | abandoned | fail_safe | no_op
    rejection_reason: str | None = None
    concept_versions: dict = field(default_factory=dict)
```

### Key class: `AssociativeIndex`

Indexes episodes by `(key_type, key_value)` pairs extracted via
`_make_keys` (mode, outcome, context, concept, agent, action, signature,
state_hash). Supports spread activation (decay 0.5, max 3 hops, threshold
0.2).

### Key class: `UnknownCluster`

```python
@dataclass
class UnknownCluster:
    cluster_id: str
    count: int
    mean_signature: dict
    variance: float
    status: str     # collecting | ready | taught | archived
    sample_ids: list = field(default_factory=list)
    first_seen: float = 0.0
    last_seen: float = 0.0
```

### Key class: `UnknownBucket`

```python
class UnknownBucket:
    def __init__(self, radius=0.2, max_clusters=100,
                 ready_for_teaching=3)
    def add(self, item) -> str              # leader clustering; returns cluster id
    def mark_taught(self, cluster_id) -> UnknownCluster | None
    def cluster_members(self, cluster_id) -> list
    def ready_clusters(self) -> list
```

Leader clustering: each item's signature is compared to cluster means by
`signature_distance`; within `radius` it joins, otherwise a new cluster is
created. Clusters become `ready` at `ready_for_teaching` members.
`mark_taught` archives a taught cluster.

### Key class: `MemorySystem`

```python
class MemorySystem:
    def __init__(self, max_episodes=100000, max_episode_age_seconds=None,
                 discrepancy_log_path=None, max_discrepancies=10000)
    def add_episode(self, episode) -> None
    def add_episodes(self, episodes) -> None
    def observe(self, agent_id, state_hash, action, outcome,
                pattern_key=None, step=None, episode_id="",
                domain="", decision_trace_id=None) -> None
    def predict_action(self, agent_id, state_hash, step=None,
                       fallback=None, fallback_predictor=None,
                       pattern_key=None) -> str | None
    def query_memory(self, keys, top_k=10) -> list
    def add_to_bucket(self, item) -> str
    def get_agent_model(self, agent_id) -> AgentModel
    def stats(self) -> dict
    # Discrepancy log (Section 9.7)
    def log_discrepancy(self, domain, kind, severity="warning",
                        episode_id=None, decision_trace_id=None,
                        expected=None, actual=None, context=None) -> Discrepancy
    def flag_discrepancy(self, domain, episode_id=None,
                         decision_trace_id=None, expected=None,
                         actual=None, context=None,
                         severity="warning") -> Discrepancy
    def get_discrepancy(self, discrepancy_id) -> Discrepancy | None
    def open_discrepancies(self) -> list[Discrepancy]
    def review_discrepancy(self, discrepancy_id, reviewed_by="human",
                           note=None) -> Discrepancy | None
    def resolve_discrepancy(self, discrepancy_id, resolution,
                            reviewed_by=None) -> Discrepancy | None
    def dismiss_discrepancy(self, discrepancy_id, note="",
                            reviewed_by=None) -> Discrepancy | None
```

### Key class: `Discrepancy` / `DiscrepancyLog`

```python
@dataclass
class Discrepancy:
    id: str
    schema_version: int = 1
    timestamp: float = 0.0
    domain: str = ""
    kind: str = "human_flag"
    severity: str = "warning"  # info | warning | critical
    episode_id: str | None = None
    decision_trace_id: str | None = None
    expected: dict[str, Any] | None = None
    actual: dict[str, Any] | None = None
    context: dict[str, Any] = field(default_factory=dict)
    status: str = "open"  # open | reviewed | resolved | dismissed
    resolution: dict[str, Any] | None = None
    reviewed_at: float | None = None
    reviewed_by: str | None = None

class DiscrepancyLog:
    def log(self, domain, kind, severity="warning", episode_id=None,
            decision_trace_id=None, expected=None, actual=None,
            context=None, timestamp=None) -> Discrepancy
    def mark_reviewed(self, discrepancy_id, reviewed_by="human", note=None)
    def resolve(self, discrepancy_id, resolution, reviewed_by=None)
    def dismiss(self, discrepancy_id, note="", reviewed_by=None)
    def get(self, discrepancy_id) -> Discrepancy | None
    def all(self) -> list[Discrepancy]
    def open_discrepancies(self) -> list[Discrepancy]
    def stats(self) -> dict
```

Kinds: `misclassification`, `unknown_object`, `prediction_error`,
`teacher_rejection`, `constraint_contradiction`, `constraint_override`,
`projection_error`, `fail_safe`, `reader_failure`, `human_flag`,
`unruled_concept`.
Resolution kinds: `teacher_rule`, `concept_edit`, `constraint_edit`,
`domain_code_edit`, `no_action`. Logging is append-only and never changes
decisions; equivalent open/reviewed entries deduplicate within a bounded
window, and the log is capped (default 10000 entries). When
`discrepancy_log_path` is set, snapshots append to JSONL (latest snapshot per
id wins on load) and persistence errors are counted without affecting
behavior.

`max_episodes = 100000` (hardening cap). On eviction, the associative index
is rebuilt so postings never retain evicted episodes.

### Unknown Bucket flow

Object matches no concept → `UNKNOWN` → added to `UnknownBucket` → clusters
with similar unknowns → cluster reaches `ready_for_teaching` (3) → human
teaches via `compile_rule` → concept added to `ObjectBook` → cluster marked
`taught`/`archived`.

---

## core/teacher.py — Block 5: One-shot teaching

### What it does

Parses a structured rule language into a `RuleAST`, validates against
positive/negative examples, and creates a `Concept`. No `eval`, no `exec`,
no dynamic imports, no LLM. The compiled rule is stored as JSON AST nodes and
evaluated by a deterministic interpreter.

### Key classes

```python
@dataclass
class Predicate:
    name: str
    args: list

@dataclass
class RuleAST:
    concept_name: str
    base: str | None
    when: list[Predicate] = field(default_factory=list)
    must_not: list[Predicate] = field(default_factory=list)
    properties: dict = field(default_factory=dict)
    actions: list = field(default_factory=list)
    threshold: float = 0.3
```

### Key function: `compile_rule`

```python
def compile_rule(rule_text: str, book: Any,
                 bucket_members: list[dict] | None = None,
                 positive_example: Any = None,
                 negative_examples: list[Any] | None = None,
                 bucket: Any = None,
                 cluster_id: str | None = None,
                 memory: Any = None,
                 domain: str = "teacher") -> Concept
```

1. Parse `rule_text` into a `RuleAST` (`parse_rule`).
2. If the concept already exists and is active, raise `TeacherError`.
3. Handle `base` concept inheritance (properties copied from base).
4. Build signature templates from `positive_example` (one-shot flow) or from
   `bucket_members` (cluster mean signature).
5. Validate: positive example must match; negative examples must not match.
   Failure raises `TeacherError`.
6. Create and return a `Concept`, added to `book`.
7. When `memory` is supplied, rejected rules log a `teacher_rejection`
   discrepancy; teaching a bucket cluster logs an `unknown_object`
   discrepancy linked to the teach episode. Logging never masks errors.

### Supported predicates

`object_is`, `has_property`, `has_color`, `color_of`, `material`,
`material_of`, `has_colors`, `size_is`, `position_is`, `agent_is`, `near`,
`attached_to`, `same_agent`, and others (full list in source).

Parsing and validation report line/column locations. `MAX_PREDICATES_PER_RULE =
256`, `MAX_RULE_CHARS = 65536`, `MAX_PREDICATE_ARGS = 64`,
`MAX_RULES_PER_CONCEPT = 1024`, `MAX_ACTIONS_PER_RULE = 256`.

### Example rule (terrain "mountain")

```
concept mountain:
  when has_property(terrain_type, mountain)
  properties symbol: mountain, terrain_type: mountain
  actions []
  threshold 0.3
```

---

## core/generalize.py — Inductive generalisation

### What it does

Deterministic attribute-based deduction — **not** neural learning. Given one or
more taught instances (N objects observed over M steps), ANYA generalises
specific object names into variables, promotes concrete class names to shared
supertypes, and captures spatiotemporal relations across time steps. Supports
multi-example Least General Generalisation (LGG) with negative example
refinement, and compiles the result into an executable predicate for runtime
matching against new objects.

The human always supplies the label and approves or corrects ANYA's proposed
generalisation. No neural networks, no embeddings, no gradient training.

### Key classes

**`InstanceDescriptor`**

```python
@dataclass
class InstanceDescriptor:
    instance_id: str
    objects: dict[str, dict]     # object_id -> descriptor dict
    steps: list[int]             # temporal steps observed
    label: str

    @property
    def object_ids(self) -> list[str]
```

### Descriptor and alignment helpers

**`extract_instance_descriptor(instance_id, objects, steps, label)`**

```python
def extract_instance_descriptor(
    instance_id: str,
    objects: dict[str, Object],
    steps: list[int] | None,
    label: str,
) -> InstanceDescriptor
```

Capture a taught instance (N objects over M steps) as descriptor dictionaries.

**`extract_object_descriptor(obj)`**

```python
def extract_object_descriptor(obj: Object) -> dict[str, Any]
```

Capture one object's symbolic descriptor: class, supertype, domain state,
material, affordances, normalised relation targets, metadata, and trajectory.

**`align_instances(instances)`**

```python
def align_instances(instances: list[InstanceDescriptor]) -> list[dict[str, str]]
```

Align object IDs across positive instances to shared role variables
(`obj_1`, `obj_2`, ...) using shared supertype, attributes, and relation
patterns.

### Key functions

**`generalise_from_multiple(positives, negatives, label, min_confidence)`**

```python
def generalise_from_multiple(
    positives: list[InstanceDescriptor],
    negatives: list[InstanceDescriptor] | None = None,
    label: str = "concept",
    min_confidence: float = 0.5,
) -> Concept
```

1. **Structural alignment**: maps object roles across instances by shared
   supertype, attributes, and relation patterns (e.g. `ball` in instance 1 ↔
   `car` in instance 2 → both `obj_1`).
2. **Multi-example LGG**: computes the most specific description covering ALL
   positive instances — keeps attributes identical across all positives, drops
   anything that varies.
3. **Negative refinement**: adds `must_not` constraints for material or
   affordance features that differ in negatives (including a material key
   whose value differs from the positive LGG).
4. **Compiles** the generalised rule into an executable `recognizer_spec` AST:
   role-aligned predicates, per-role supertype constraints, all relation
   targets (each target must be present), and — when positives carry
   trajectory observations — a minimum trajectory-length predicate.

Returns a `Concept` with `status="provisional"`, `proposed_by="induction"`,
and `layer="deduced"`.

**`generalise_instance(objects, label, steps=None, min_confidence=0.5)`**

Single-instance wrapper around `generalise_from_multiple()` — for backward
compatibility with single taught instances.

**`match_concept_against_objects(recognizer_spec, bound_objects, book=None)`**

```python
def match_concept_against_objects(
    recognizer_spec: dict[str, Any] | None,
    bound_objects: dict[str, Object],
    book: Any = None,
) -> bool
```

Evaluates a compiled `recognizer_spec` against a set of bound objects (role
name → `Object` mapping) at runtime. Returns `True` if all `when` predicates
satisfy and no `must_not` predicates fire.

**`concept_has_executable_rule(concept)`**

```python
def concept_has_executable_rule(concept: Concept) -> bool
```

True when the concept has a `recognizer_spec` or a parseable `human_rule`
(including generalised rule text); used to detect unruled induced concepts.

### Example: learning "collision" from two positives + one negative

```python
from core.generalize import generalise_from_multiple, extract_instance_descriptor
from core.object import Object

# Positive 1: ball hits wall and stops
ball = Object(id="ball_1", class_name="ball", supertype="rigid_body",
              material={"rigid": True}, affordances=["can_move", "can_collide"],
              relations={"collision_course": ["wall_1"]})
wall = Object(id="wall_1", class_name="wall", supertype="rigid_body",
              material={"rigid": True}, affordances=["can_block"], relations={})
pos1 = extract_instance_descriptor("p1", {"ball_1": ball, "wall_1": wall},
                                    [0, 1, 2], "COLLISION")

# Positive 2: car hits barrier and stops (different objects, same pattern)
car = Object(id="car_1", class_name="car", supertype="rigid_body",
             material={"rigid": True}, affordances=["can_move", "can_collide"],
             relations={"collision_course": ["barrier_1"]})
barrier = Object(id="barrier_1", class_name="barrier", supertype="rigid_body",
                 material={"rigid": True}, affordances=["can_block"], relations={})
pos2 = extract_instance_descriptor("p2", {"car_1": car, "barrier_1": barrier},
                                   [0, 1, 2], "COLLISION")

# Negative: bouncing ball (does not stop)
bouncy_ball = Object(id="ball_1", class_name="ball", supertype="rigid_body",
                     material={"rigid": True, "bouncy": True},
                     affordances=["can_move", "can_collide"],
                     relations={"collision_course": ["wall_1"]})
neg1 = extract_instance_descriptor("n1", {"ball_1": bouncy_ball, "wall_1": wall},
                                   [0, 1, 2], "BOUNCE")

concept = generalise_from_multiple(
    positives=[pos1, pos2], negatives=[neg1], label="COLLISION"
)

# concept.human_rule contains:
#   when obj_1 and obj_2 are objects
#     and obj_1, obj_2 share supertype 'rigid_body'
#     and obj_1.material.rigid == True
#     and obj_1.affordances contains 'can_collide'
#     and obj_2.material.rigid == True
#     and obj_2.affordances contains 'can_block'
#     and must_not:
#       obj_1.material.bouncy != True
#     then concept = COLLISION

# Match new objects:
#   truck + gate  → True   (satisfies all predicates)
#   sandbag + debris → False (sandbag.material.rigid != True)
#   bouncing ball + wall → False (must_not constraint fires)
```

**`teach_instance(objects, label, book, steps, ...)`** — human-in-the-loop
induction entry point in `core/teacher.py`. Creates layer 0 (human rule) and
layer 1 (ANYA deduced, named `label::L1`) concepts in the Object Book. Raises
`TeacherError` if `label` already exists or `objects` is empty.

**`deduce_from(parent_concept, objects, book, label, steps, ...,
max_layers=3)`** — creates additional deduction layers (`label::L{n}`) chained
via `parent_concept` and `concept_chain`. Raises `ValueError` when the next
layer exceeds `max_layers`; an identical existing layer is reused, and a
different existing layer is never overwritten.

**`evaluate_concept_chain(concept, bound_objects, book, max_layers=3,
current_layer=0)`** — walks `parent_concept` and `composition` links up to
`max_layers` parent/composition hops (depth 0 is `concept`, so `max_layers=3`
reaches from layer 3 to a layer-0 human root; `max_layers=0` evaluates only the
concept itself), returning `(matched, chain_trace)`. The concept's own
executable rule is primary; explicit composition (`AND`/`OR`) constrains the
match when present, and parent lineage contributes provenance/fallback.
Composition `parameters.role_map` maps each base concept's roles onto the
global bound-object names (`{base_name: {base_role: bound_role}}`), so base
concepts created on different local templates can share objects. An unruled
root evaluates to `False`; an unruled ancestor inside a parent chain is neutral.
For explicit composition bases, missing, cyclic, or unruled bases evaluate as
`False`: `AND` requires every base to match (a missing/unruled base fails the
composition), while `OR` succeeds if any base matches.

> **Live demo:** `demos/visualize_av_deduction.py` (see
> `docs/18_av_deduction_demo.md`) evaluates `APPROACHES ∧ BLOCKS → STOPS_AT`
> on every tick of an AV corridor scene, displaying per-concept match status
> and the chain trace in a PySide6 + pygame visualiser. This is the same
> `evaluate_concept_chain()` call — the visualiser just wraps it in a live UI.
>
> **Note (opt-in Thought-Copy deductions):** By default
> (`enable_thought_deductions=False`), the Thought Engine does not call
> `evaluate_concept_chain()`. When `enable_thought_deductions=True` and a
> `book` is supplied, `_run_thought_deduction_cycle()` evaluates executable
> concepts in `active`/`provisional` status — including rule-backed concepts
> and compositions — inside each Thought Copy (`WorldState.deductions`),
> calling `profile.derive_relations()` before evaluation and
> `profile.apply_deduction_effect()` synchronously at the end of each pass
> **only for `status == "active"` (human-promoted)** concepts. `provisional`
> concepts are recorded for observation and never mutate the Thought Copy.

**`compose_concepts_from_matches(matches, book, max_compositions=8,
max_slots=6, *, add_to_book=True, existing_proposals=None)`** — inspects pairs
of distinct non-composed, non-retired concepts that matched in the same step
and share at least one object ID (skipping self-pairs and parent/child lineage
pairs), unifies object IDs into deterministic global roles (`obj_1`, `obj_2`,
…), deduplicates by canonical `(sorted_bases, sorted_role_map)`, and creates a
**`status="provisional"`** composed `Concept` (`operator="AND"`,
`proposed_by="auto_composition"`, `layer="composed"`). With `add_to_book=True`
(default) it is added to `book`; with `add_to_book=False` the book is left
untouched and the proposal is returned only in the summary. `existing_proposals`
lets non-committing callers deduplicate against earlier proposals. Each summary
includes `name`, `bases`, `role_map`, `objects`, `status`, and a serializable
`definition` (`Concept(**definition)` can reconstruct it after review). Never
overwrites existing concepts (`::2`, `::3`, … on name collision) and never
self-promotes. Returns summary dicts for newly proposed compositions.

During Thought-Copy projection the engine calls this helper with
`add_to_book=False` and accumulates proposals on
`DecisionTrace["deductions"]["auto_composed"]`; the shared `ObjectBook` is
never mutated by projection.

**`log_unruled_concept(memory, concept, domain, decision_trace_id=None,
objects_involved=None, reason="concept has no executable rule",
episode_id=None)`** — logs a concept with no executable rule (`human_rule`
and `recognizer_spec` both absent/unusable) as an `unruled_concept`
discrepancy (severity: `info`) and returns its discrepancy ID (or `None` when
`memory` is `None`). The concept is **not acted upon** — it stays
`provisional` and is never added as an active constraint.

**`refine_concept(concept, correction, new_label=None)`**

```python
def refine_concept(
    concept: Concept,
    correction: str,
    new_label: str | None = None,
) -> Concept
```

Apply a human correction to a proposed concept (optionally renaming it),
append a `correction` version-history snapshot, and return the updated
concept.

**`induce_from_interaction(objects, label, book, steps=None, max_layers=3,
memory=None, domain="engine", decision_trace_id=None, min_confidence=0.5,
parent_concept=None, episode_id=None)`** — engine-triggered induction entry
point used during agent-agent projection. Generalises from the interacting
objects at layer 1 (or `parent.layer_index + 1`), clamps/checks `max_layers`
(returning `reason="layer_cap"` when exceeded), reuses an existing identical
induced concept, and never overwrites an existing human/other concept (falling
back to a unique `::L{n}` / `::2` name). Returns `{"concept", "induced",
"logged_unruled", "has_rule", "discrepancy_id", "reason", "layer_index"}`.
If the induced concept has no rule, it is stored as provisional, logged, and
not acted upon.

---

## core/persistence.py — Block 5: Persistence

### What it does

Atomic save/load with corruption detection, quarantine, backup, and migration.
All writes are atomic (temp file + fsync + rename). Corrupt files are
quarantined, not silently ignored.

### Key functions

```python
def save_book(book: ObjectBook, path: str) -> None
def load_book(path: str) -> ObjectBook
def save_world(world: WorldState, path: str) -> None
def load_world(path: str) -> WorldState
def append_trace(path: str, trace: dict) -> None
def load_traces(path: str) -> list
def append_episode(path: str, episode: dict) -> None
def load_episodes(path: str) -> list
def append_discrepancy(path: str, discrepancy: dict) -> None
def load_discrepancies(path: str) -> list
def save_agents(models: Any, path: str) -> None
def load_agents(path: str) -> dict
def save_unknown_bucket(bucket: Any, path: str) -> None
def load_unknown_bucket(path: str) -> Any
def backup(path: str) -> str
def restore_backup(path: str) -> None
def migrate_file(...) -> None
```

Serialization helpers: `_serialize_object`, `_deserialize_object`,
`_serialize_goal`, `_deserialize_goal`, `_serialize_constraint`,
`_deserialize_constraint`, `_jsonl_header`, `_write_jsonl_file`,
`_append_jsonl_record`, `_load_jsonl_records`.

`save_world()`/`load_world()` include `WorldState.deductions` (deep-copied
deduction record dicts), so Thought-Copy deduction observations round-trip.
Deduction records are intentionally excluded from `state_hash()`, which hashes
only canonical world state; active deduction effects that mutate object state
or context are still reflected through those fields.

### JSONL record types

Concepts, worlds, agents, and unknown buckets use JSON envelopes; episodes,
traces, and discrepancies use append-only JSONL files with headers for type
safety. Discrepancy snapshots sharing an id fold to the latest snapshot on
load.

---

## core/errors.py — Error hierarchy

### What it does

The exception hierarchy used across the core. Every error carries context so
failures are traceable to a specific rule, line, or value.

### Key errors

| Error | Meaning |
|-------|---------|
| `AnyaError` | Base exception |
| `PerceptionError` | Reader/perception failure |
| `ConceptError` | Concept-related failure |
| `TeacherError` (defined in `core/teacher.py`) | Reject a teacher edit (subclass of ConceptError) |
| `PersistenceError` | Save/load failure |
| `ProjectionError` | Thought Copy projection failure |
| `PluginError` | Plugin registration/selection failure |
| `FailSafeRequired` | Three consecutive reader failures; fail-safe needed |

---

## core/profile.py — DomainProfile contract

### What it does

`DomainProfile` — the single extension point for a domain (Section 4.1).
Every domain supplies one of these. The five core blocks read only these
fields and hooks; they never import a domain module.

### Key dataclasses

**`SignatureChannel`**

```python
@dataclass(frozen=True)
class SignatureChannel:
    name: str
    length: int
    extractor: Callable[..., Any] | None = None
    metric: str = "weighted_l2"
    weight: float = 1.0
```

**`ActionSchema`**

```python
@dataclass
class ActionSchema:
    name: str
    primitive: str                  # one of CANONICAL_PRIMITIVES or "custom:..."
    parameters: dict = field(default_factory=dict)
    preconditions: list = field(default_factory=list)
    effects: list = field(default_factory=list)
    cost_spec: dict = field(default_factory=dict)
    supported_domains: list = field(default_factory=list)
```

**`ConflictRule`**

```python
@dataclass
class ConflictRule:
    name: str
    predicate: Any = None
    description: str = ""
```

**`DomainProfile`**

```python
@dataclass(frozen=True)
class DomainProfile:
    name: str
    state_schema: dict
    state_space: str            # metric | grid | graph | symbolic | custom
    time_kind: str              # continuous | discrete | event

    signature_channels: dict = field(default_factory=dict)
    relation_vocabulary: dict = field(default_factory=dict)
    action_schemas: list = field(default_factory=list)
    conflict_rules: list = field(default_factory=list)
    policy_features: dict = field(default_factory=dict)
    teacher_predicates: dict = field(default_factory=dict)
    modes: dict = field(default_factory=dict)
    constraints: list = field(default_factory=list)
    constraint_precedence: list = field(
        default_factory=lambda: ["physical", "contextual", "personal"])
    fail_safe: str = ""
    configuration: dict = field(default_factory=dict)
```

### Field-by-field

| Field | Meaning |
|-------|---------|
| `name` | Domain identifier (e.g. `"chess"`, `"maze"`, `"av"`). Non-empty. |
| `state_schema` | Which fields of `domain_state` are canonical (e.g. `{"fields": [...]}`). |
| `state_space` | `"metric"`, `"grid"`, `"graph"`, `"symbolic"`, `"custom"`. |
| `time_kind` | `"continuous"`, `"discrete"`, `"event"`. |
| `signature_channels` | Named `SignatureChannel`s for recognition. Max `MAX_SIGNATURE_CHANNELS = 256`. |
| `relation_vocabulary` | Relation predicates for `derive_relations`. Max `MAX_RELATION_VOCAB = 4096`. |
| `action_schemas` | `ActionSchema`s the domain supports. Max `MAX_ACTION_SCHEMAS = 4096`. |
| `conflict_rules` | Domain-registered conflict predicates. Max `MAX_CONFLICT_RULES = 4096`. |
| `policy_features` | Policy configuration. |
| `teacher_predicates` | Predicates available to the teacher. |
| `modes` | `Mode` table keyed by mode id. Max `MAX_MODES = 4096`. |
| `constraints` | `Constraint` list. Max `MAX_CONSTRAINTS = 4096`. |
| `constraint_precedence` | Category precedence order (default: physical, contextual, personal). |
| `fail_safe` | Name of the fail-safe hook (e.g. `"game_over"`, `"freeze_at_position"`). |
| `configuration` | Weights, thresholds, unknown policy. Max `MAX_CONFIG_KEYS = 1024`. |

### Optional hooks (defaults are no-ops)

`make_book`, `make_world`, `generate_candidates`, `apply_candidate`,
`evaluate_candidate`, `find_at_risk`, `fallback_modes`, `invoke_fail_safe`,
`active_agent_ids`, `predict_agent_action`, `is_terminal`,
`constraint_is_hard`, `conflict_is_hard`, `goal_deadline_exceeded`,
`canonical_state`.

### Canonical primitives

```python
CANONICAL_PRIMITIVES = frozenset({
    "move", "rotate", "scale", "stop", "attach", "detach",
    "insert", "mode_switch",
})
```

Custom primitives use the `custom:` prefix. `validate_action_schema`
rejects unknown primitives.

### Validation

`__post_init__` validates: non-empty name, collection size caps
(`MAX_ACTION_SCHEMAS`, `MAX_CONFLICT_RULES`, `MAX_CONSTRAINTS`,
`MAX_SIGNATURE_CHANNELS`, `MAX_CONFIG_KEYS`, `MAX_RELATION_VOCAB`).
`validate_mode` checks mode records and transition targets.

## Where to go next

- `04_building_a_domain.md` — step-by-step guide to writing a new domain.
- `05_chess_example.md` — chess walkthrough (code on `master` under `domains/chess/`).
- `06_maze_example.md` / `07_terrain_example.md` — maze and terrain
  walkthroughs (code on `master` under `domains/maze/` and `demos/terrain_bucket_demo.py`).
- `08_glossary.md` — plain-English definitions.


```




---

## core/tracking.py — Block 1: Tracking

### What it does

Matches detections across frames, assigns object/agent IDs, and handles
lost/reacquire.

### Key class: `Tracker`

```python
class Tracker:
    def __init__(self, max_missed_frames=5, position_gate=1.0,
                 velocity_gate=None, association_metric=None)
```

- Associates detections to existing tracks by position and velocity gating.
- Re-acquires lost tracks by signature + position (not full state equality,
  since position changes).
- Assigns new object IDs (`obj_0001`, ...) and agent IDs (`agent_1`, ...).
- Hardening caps total tracks (`MAX_TRACKS`).

### Key class: `Track`

```python
@dataclass
class Track:
    track_id: str
    object_id: str
    last_position: tuple | None
    last_velocity: tuple | None
    last_state: dict
    lost: bool
    missed_frames: int
    last_seen: float
```

---

# Appendix A — Remaining Public API Reference

This appendix covers public classes and functions that appear in the source
but were not given a dedicated section above. They are listed module by
module with signatures and brief usage notes.

## core/profile.py — additional public functions

### `canonicalize_value`

```python
def canonicalize_value(value: Any) -> Any
```

Return a deterministic JSON-compatible representation of `value`. Handles
dicts (sorted keys), lists/tuples, sets (sorted by JSON dump), floats
(NaN/Infinity/zero normalization), and bytes (hex). Used throughout the core
for content-addressed hashing and stable comparisons.

### `DomainProfile.canonical_state`

```python
def canonical_state(self, state: dict[str, Any]) -> Any
```

Return the canonical JSON-compatible representation of an object's
`domain_state`, using the profile's `state_schema` fields/exclude lists and
`canonicalize_value`. Used for state hashing and change detection.

### `DomainProfile.apply_context_fact`

```python
def apply_context_fact(self, world: Any, fact: dict[str, Any]) -> bool
```

Apply a single incoming context fact to the world. Default implementation
returns `False` (no context facts applied). Domains override to inject
external observations (e.g. traffic light state changes) before the decision
cycle.

### `DomainProfile.invoke_context_fact`

```python
def invoke_context_fact(self, world: Any, fact: dict[str, Any]) -> bool
```

Invoke a context fact (distinct from applying it). Default returns `False`.
Domains override when a context fact should trigger an immediate side effect
rather than just being recorded.

---

## core/book.py — additional public functions

### `concept_snapshot`

```python
def concept_snapshot(concept: Concept) -> dict[str, Any]
```

Return a full deep snapshot of a `Concept` (`copy.deepcopy(concept.__dict__)`)
for version history. Used by `ObjectBook.record_version`.

### `ObjectBook.promote`

```python
def promote(self, concept_name: str, author: str = "system") -> None
```

Promote a `provisional` concept to `active`, incrementing its version and
recording a version-history entry with change type `"promoted"`.

### `ObjectBook.demote`

```python
def demote(self, concept_name: str, author: str = "system") -> None
```

Return a promoted concept to `provisional` status, incrementing its version
and recording a version-history entry with change type `"demote"`. Used by the
AV visualiser instead of assigning `Concept.status` directly.

### `ObjectBook.retire`

```python
def retire(self, concept_name: str, author: str = "system") -> None
```

Retire a concept (set `status = "retired"`), increment its version, and
record a version-history entry with change type `"retired"`. Retired concepts
are skipped by `active_concepts()` and `classify()`.

---

## core/copy.py — kinematic projection

### `project_kinematics`

```python
def project_kinematics(obj: Object, dt: float,
                       velocity_key: str = "velocity",
                       position_key: str = "position") -> dict[str, float] | None
```

Project an object's kinematic state forward by `dt` seconds: position +=
velocity × dt. Returns the new position dict or `None` if the object has no
kinematics/space data. Used by the engine's kinematic projection path.

### `apply_kinematic_projection`

```python
def apply_kinematic_projection(world: WorldState, dt: float) -> None
```

Apply kinematic projection to every object in `world` that has velocity and
position data, mutating their `space` and `domain_state` in place. Used to
project time forward on a Thought Copy without generating explicit action
candidates.

---

## core/engine.py — `WorkingState`

```python
class WorkingState:
    world: Any = None
    touched_ids: set[str] = field(default_factory=set)
    touched_classes: set[str] = field(default_factory=set)
    touch_all: bool = False
    injection_ids: list[str] = field(default_factory=list)
    details: list[dict[str, Any]] = field(default_factory=list)
```

Defined at the end of `core/engine.py` (line 2375). Returned by
`ThoughtEngine._apply_context_facts` alongside the thought world; tracks
which objects and classes were touched by context-fact injection, plus
details for the trace's `working_memory_details` / `context_injection_details`.

---

## core/goal.py — `GoalStack.resolve_conflicts`

```python
def resolve_conflicts(self) -> dict[str, Any]
```

Resolve conflicts among active goals (e.g. competing deadlines or priorities)
and return a dict describing which goals were kept, abandoned, or adjusted.
Called by the engine during candidate evaluation when goals conflict.

---

## core/constraint.py — violation aggregation and versioning

### `aggregate_violations`

```python
def aggregate_violations(records: list[dict[str, Any]]) -> dict[str, Any]
```

Aggregate a list of per-constraint evaluation records into a single summary:
total weighted violation, hard/soft breakdown, and per-category totals. Used
by the engine to combine all constraint results for a candidate.

### `precedence_order`

```python
def precedence_order(...) -> list[str]
```

Apply constraint category precedence (physical → contextual → personal by
default) to order violations. Hard constraints in higher-precedence categories
are enforced before lower-precedence ones.

### `constraint_version_entry`

```python
def constraint_version_entry(constraint: Any, change_type: str,
                             summary: str, author: str) -> dict[str, Any]
```

Build a version-history entry dict for a `Constraint` change, including the
constraint's current state, change type, summary, author, and timestamp.

---

## core/mode.py — `mode_action_schemas`

```python
def mode_action_schemas(modes: dict[str, Any] | None,
                        mode: str) -> list[str]
```

Return the list of action schema names active in a given mode, drawn from the
mode's `action_schemas` field. Used by the engine to filter candidate
generation to schemas valid in the current mode.

---

## core/policy.py — `StrategyShift` and `AgentModel` details

### `StrategyShift`

```python
@dataclass
class StrategyShift:
    old_pattern: str
    new_pattern: str
    episode_id: str
    timestamp: float

    def from_pattern(self) -> str
    def to_pattern(self) -> str
    def to_dict(self) -> dict[str, Any]
```

Recorded when two consecutive prediction mistakes occur. Marks a transition
from one observed action pattern to another and triggers a short exploration
window.

### `AgentModel` additional methods

```python
def add_observation(self, state_hash, action, outcome,
                    pattern_key=None, step=None, episode_id="") -> None
def note_prediction(self, state_hash: str, predicted: str,
                    actual: str, step: int | None = None) -> None
def predict_detailed(self, state_hash: str,
                     step: int | None = None,
                     fallback: str | None = None,
                     fallback_predictor: Any = None,
                     pattern_key: str | None = None
                     ) -> tuple[str | None, float, str]
    # returns (predicted_action, confidence, pattern_used)
def record_strategy_shift(self, old_pattern: str, new_pattern: str,
                          episode_id: str) -> None
def update_accuracy(self, correct: int, total: int) -> None
```

`AgentModel` tracks per-agent observation history (state hash → action →
outcome), computes prediction confidence, detects strategy shifts, and
updates accuracy over time. All classical counting — no learned weights.

---

## core/memory.py — `signature_distance`

```python
def signature_distance(sig_a: dict[str, list[float] | None],
                       sig_b: dict[str, list[float] | None]) -> float
```

Compute the distance between two signature dicts using the weighted-L2
metric across all channels present in either. Returns 0.0 for identical
signatures, larger values for more different ones. Used by `UnknownBucket`
leader clustering and `ObjectBook` combined confidence.

---

## core/teacher.py — rule parsing and spec serialization

### `parse_rule`

```python
def parse_rule(text: str) -> RuleAST
```

Parse the structured teaching rule language into a `RuleAST`. Reports
line/column locations on syntax errors. The grammar supports `concept`,
`when`, `must_not`, `properties`, `actions`, `threshold`, and `base`.
`has_property` accepts dotted property paths such as `material.rigid` and
`supertype`.

### `predicate_to_spec` / `predicate_from_spec`

```python
def predicate_to_spec(predicate: Predicate) -> dict[str, Any]
def predicate_from_spec(spec: dict[str, Any] | Predicate) -> Predicate
```

Serialize/deserialize a `Predicate` to/from a plain dict spec (JSON-safe).
Used for persisting taught rules.

### `rule_to_spec` / `rule_from_spec`

```python
def rule_to_spec(ast: RuleAST) -> dict[str, Any]
def rule_from_spec(spec: dict[str, Any] | RuleAST) -> RuleAST
```

Serialize/deserialize a full `RuleAST` to/from a plain dict spec (JSON-safe).
Used for persisting compiled concepts.

### `match_rule_against_object`

```python
def match_rule_against_object(ast: RuleAST, obj: Any,
                              book: Any = None,
                              world: Any = None) -> bool
```

Evaluate a parsed `RuleAST`'s `when`/`must_not` predicates against an
object. Returns True only if all `when` predicates hold and no `must_not`
predicate holds.

### `match_rule_spec`

```python
def match_rule_spec(spec: dict[str, Any] | RuleAST, obj: Any,
                    book: Any = None,
                    world: Any = None) -> bool
```

Evaluate a persisted rule spec (JSON nodes) against an object by converting
to a `RuleAST` and calling `match_rule_against_object`. Generalised specs
with a `roles` list are dispatched to `match_concept_against_objects()`:
multi-role specs accept a `{role: Object}` mapping and single-role specs also
accept one object directly.

### `teach_instance`

```python
def teach_instance(objects, label, book, steps=None, min_confidence=0.5,
                   memory=None, domain="teacher") -> dict[str, Concept]
```

Human-in-the-loop induction entry point. Creates layer 0 (active human rule)
and layer 1 (provisional deduced generalisation named `label::L1`) in the
Object Book; optionally records a teaching episode in `memory`.

### `deduce_from`

```python
def deduce_from(parent_concept, objects, book, label=None, steps=None,
                min_confidence=0.5, max_layers=3) -> Concept
```

Create the next deduced layer (`label::L{n}`) linked through
`parent_concept`/`concept_chain`. Raises `ValueError` when the next layer
would exceed `max_layers`; reuses an identical same-lineage layer instead of
overwriting or duplicating it.

---

## core/persistence.py — safe mode and lifecycle

### `enter_safe_mode`

```python
def enter_safe_mode(reason: str) -> None
```

Enter the framework-wide safe mode: persistence writes are quarantined,
new episodes are not accepted, and the system awaits acknowledgement.

### `acknowledge_safe_mode`

```python
def acknowledge_safe_mode() -> None
```

Acknowledge safe mode, allowing normal operation to resume (writes remain
atomic and corruption-checked).

### `is_safe_mode`

```python
def is_safe_mode() -> bool
```

Return True if the framework is currently in safe mode.

---

## Appendix B — Helper and Internal Functions

The following functions are module-level public names in `core/` but are
mostly helpers used internally by the public API. They are listed here for
completeness.

### `core/errors.py` — base exception

```python
class AnyaError(Exception):
```

Base exception for all ANYA errors. Every other error class
(`PerceptionError`, `ConceptError`, `TeacherError`, `PersistenceError`,
`ProjectionError`, `PluginError`, `FailSafeRequired`) subclasses this.

### `core/signature.py` — channel and extraction helpers

```python
def clip01(value: float) -> float
def normalize_channel(values: Iterable[float], length: int | None = None) -> list[float]
def channel_is_valid(...) -> bool
def build_validity_mask(...) -> dict[str, bool]
def channel_distance(...) -> float
def channel_confidence(...) -> float
def channel_confidences(...) -> dict[str, float]
def extract_shape_signature(contour: Sequence[Sequence[float]]) -> list[float] | None
def extract_movement_signature(trajectory: Sequence[Sequence[float]]) -> list[float] | None
def extract_acceleration_signature(trajectory: Sequence[Sequence[float]]) -> list[float] | None
def extract_partial_contour_signature(visible_arc: Sequence[Sequence[float]]) -> list[float] | None
```

Low-level building blocks for signature extraction:
- `clip01` clamps a value to [0, 1].
- `normalize_channel` pads/truncates a vector to a fixed length.
- `channel_is_valid` / `build_validity_mask` determine whether a channel has
  enough data to be usable.
- `channel_distance` / `channel_confidence` / `channel_confidences` compute
  per-channel weighted-L2 distance and confidence.
- `extract_shape_signature` produces the 41-value shape channel from a closed
  contour (Fourier + Hu + curvature + aspect + fill).
- `extract_movement_signature` produces the 52-value movement channel from a
  trajectory.
- `extract_acceleration_signature` produces the 20-value acceleration channel.
- `extract_partial_contour_signature` handles partially visible (open) contours
  by closing them with a chord before extracting the shape channel.

### `core/persistence.py` — serialization helpers

```python
def serialize_callable(obj: Any) -> Any
def is_registry_descriptor(value: Any) -> bool
```

`serialize_callable` converts a callable (or registry descriptor) into a
JSON-serializable form for persistence. `is_registry_descriptor` checks
whether a value is a registered callable descriptor.

### `core/copy.py` — relation helpers

```python
def same_agent_two_actions(
    world: WorldState, candidate: dict[str, Any],
    agent_id: str | None
) -> tuple[bool, str, dict[str, Any]]
```

Conflict-resolution helper (Section 7.4): returns `(True, reason, details)`
when the same agent already has an action projected in this step. Defined in
`core/copy.py` but not currently invoked by any caller.

---

## Summary of public API surface

| Module | Classes | Functions / methods covered in main text | Functions / methods in Appendix A |
|--------|---------|------------------------------------------|-----------------------------------|
| `object.py` | `Object` | ✅ | — |
| `profile.py` | `SignatureChannel`, `ActionSchema`, `ConflictRule`, `DomainProfile` | ✅ fields & hooks | `canonicalize_value`, `canonical_state`, `apply_context_fact`, `invoke_context_fact` |
| `reader.py` | `PerceptionResult`, `PerceptionPlugin`, `ReaderRegistry` | ✅ | — |
| `signature.py` | — | ✅ `build_visual_signature`, `combined_confidence`, `state_hash`, `action_hash` | `clip01`, `normalize_channel`, `channel_is_valid`, `build_validity_mask`, `channel_distance`, `channel_confidence`, `channel_confidences`, `extract_shape_signature`, `extract_movement_signature`, `extract_acceleration_signature`, `extract_partial_contour_signature`, `signature_distance` (Appendix A/B) |
| `tracking.py` | `Track`, `Tracker` | ✅ | — |
| `book.py` | `Concept`, `MatchResult`, `ObjectBook` | ✅ classify flow | `concept_snapshot`, `promote`, `retire` |
| `copy.py` | `WorldState`, `ConflictEvent`, `ConflictResolution`, `ConflictResolver` | ✅ | `project_kinematics`, `apply_kinematic_projection`, `same_agent_two_actions` (Appendix A/B) |
| `relations.py` | — | ✅ `derive_relations` | — |
| `engine.py` | `UnknownPolicy`, `WorkingMemory`, `Candidate`, `DecisionTrace`, `EngineConfig`, `ThoughtEngine`, `WorkingState` | ✅ decision cycle | `WorkingState` |
| `goal.py` | `Goal`, `GoalStack` | ✅ | `GoalStack.resolve_conflicts` |
| `constraint.py` | `Constraint` | ✅ `evaluate_constraint`, `resolve_violation` | `aggregate_violations`, `precedence_order`, `constraint_version_entry` |
| `mode.py` | `Mode` | ✅ `reachable_modes`, `mode_graph` | `mode_action_schemas` |
| `policy.py` | `AgentObservation`, `StrategyShift`, `AgentModel` | ✅ prediction flow | `StrategyShift` accessors, `AgentModel` additional methods |
| `memory.py` | `Episode`, `UnknownCluster`, `UnknownBucket`, `MemorySystem`, `AssociativeIndex` | ✅ | `signature_distance` |
| `teacher.py` | `Predicate`, `RuleAST`, `TeacherError` | ✅ `compile_rule` | `parse_rule`, `predicate_to_spec/from_spec`, `rule_to_spec/from_spec`, `match_rule_against_object`, `match_rule_spec`, `teach_instance`, `deduce_from` |
| `generalize.py` | `InstanceDescriptor` | ✅ `generalise_from_multiple`, `generalise_instance`, `match_concept_against_objects`, `concept_has_executable_rule`, `evaluate_concept_chain`, `compose_concepts_from_matches`, `log_unruled_concept`, `induce_from_interaction`, `refine_concept`, `extract_instance_descriptor`, `extract_object_descriptor`, `align_instances` | — |
| `persistence.py` | — | ✅ save/load functions | `enter_safe_mode`, `acknowledge_safe_mode`, `is_safe_mode`, `serialize_callable`, `is_registry_descriptor` (Appendix A/B) |
| `errors.py` | All exception classes | ✅ | `AnyaError` (Appendix B) |

Every public class, function, and method in `core/` is now referenced
somewhere in this documentation. Internal helpers (names starting with `_`)
are implementation details and are intentionally not documented as public API.


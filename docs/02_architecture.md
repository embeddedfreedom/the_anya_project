# 02 — Architecture

This document tours ANYA's architecture block by block, with diagrams,
plain-language explanations, and references to the actual code. It assumes you
have read `01_introduction.md`.

## The big picture: end-to-end decision cycle

ANYA's decision cycle works like this:

```
raw input
   │
   ▼
┌─────────────────┐
│ Block 1: Reader │  turns raw input (FEN, maze grid, contours,
│ PerceptionPlugin│  job table) into Object records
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
│    & Teaching   │  one-shot human rules, persists everything
└─────────────────┘
```

Every domain plugs in through a single extension point: the `DomainProfile`
(Section 4.1 of ANYA Foundation). The core never imports a domain module.

---

## Block 1 — Reader: turning raw input into objects

### Purpose

Convert whatever the domain receives (a FEN string, a 2D maze array, camera
contours, a job table) into `Object` records. The reader never mutates the
world or the book — it only produces objects.

### Key types

**`core/object.py` — `Object`**

The universal record for every entity in the world:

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
    semantic_class: str | None = None     # e.g. "pedestrian", "vehicle", "job"
    affordances: list[str] = field(default_factory=list)  # e.g. "can_move"
    threat_level: float = 0.0             # 0.0 harmless .. 1.0 critical
    predictability: float = 1.0           # 1.0 predictable .. 0.0 erratic
```

`__post_init__` clamps collection sizes and clamps `threat_level` /
`predictability` to `[0, 1]`. Empty `id` becomes `"unnamed_object"`.

**`core/reader.py` — `PerceptionResult`, `PerceptionPlugin`, `ReaderRegistry`**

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

`ReaderRegistry` validates plugins against
`REQUIRED_ATTRIBUTES = ("name", "version", "modalities", "supported_domains")`,
tracks them, counts consecutive failures, and raises `FailSafeRequired`
(Section 9.9) after three consecutive degraded/failed frames. A failed plugin
is disabled for the session.

**`core/signature.py` — classical signature extraction**

Extracts visual channels from contours and trajectories:

| Channel | Length | What it captures |
|---------|--------|------------------|
| shape | 41 values | Fourier descriptors (16), Hu moments (7), curvature histogram (16), aspect ratio, fill ratio |
| movement | 52 values | Normalized trajectory, velocity profile, curvature profile, endpoint cosines |
| acceleration | 20 values | Binned acceleration means |

`build_visual_signature(contour=None, trajectory=None)` returns a signature
dict and validity mask. `combined_confidence(...)` computes weighted-L2
combined confidence over valid channels. `state_hash` / `action_hash` produce
content-addressed hashes (Section 11.6). All classical signal processing —
no neural networks, no embeddings.

**`core/tracking.py` — `Tracker`**

Matches detections across frames, assigns object/agent IDs, handles
lost/reacquire. Re-acquires lost tracks by signature + position (not full
state equality, since position changes). Hardening caps total tracks
(`MAX_TRACKS`).

### Example: chess reader

A chess reader reads a FEN string like
`rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1` and emits one
`Object` per piece: `white_pawn` on a2, `white_rook` on a1, etc. Each object
carries `domain_state = {"symbol": "P", "color": "white", "square": "a2", ...}`.

The reader produces objects only. Recognition happens in Block 2.

---

## Block 2 — Object Book: recognizing objects

### Purpose

Match each perceived object against named concepts and decide what it is.

### Key types

**`core/book.py` — `Concept`, `MatchResult`, `ObjectBook`**

```python
@dataclass
class Concept:
    name: str
    version: int = 1
    status: str = "active"          # active | provisional | disputed | retired
    source: str = "human_taught"    # human_taught | autonomously_induced | composed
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
    match_count / dispute_count / rejection_count: int = 0
```

```python
@dataclass
class MatchResult:
    status: str          # MATCH | UNKNOWN | DISPUTED
    concept: Concept | None = None
    confidence: float = 0.0
    alternatives: list[tuple[str, float]] = field(default_factory=list)
    provisional: bool = False
```

```python
class ObjectBook:
    def __init__(self, concepts=None)
    def add(self, concept) -> None
    def active_concepts(self) -> list[Concept]
    def classify(self, obj: Object) -> MatchResult
```

### How `classify` works (Section 6.3)

1. Skip non-active/provisional concepts or expired ones (`valid_until`).
2. For each active concept, compute combined confidence:
   - **Symbolic path** — exact `obj.class_name == concept.name` → confidence 1.0.
   - **Signature path** — combined confidence over valid signature channels
     using weighted-L2 distance. If no signature channel is valid, confidence
     is 0.0. A predicate rule on a signature concept acts as an additional
     filter.
   - **Predicate path** — if the concept has a human-taught rule or recognizer
     spec, evaluate it; if it fails, confidence is 0.0.
   - **Behavioral fallback** — an unknown object that behaves like a known
     concept (matching affordances / behavioral signature) can still be
     recognized.
3. Keep candidates with `confidence >= min_confidence`.
4. Sort: confidence desc, specificity desc, concept name asc (deterministic).
5. If none → `UNKNOWN`. If top two within 0.05 confidence → `DISPUTED`
   (both concepts record a dispute). Else → `MATCH` (top concept records a
   match).

Concepts support versioning (`record_version`, `restore`) and expiration
(`is_expired`). One-shot human teaching (`core.teacher.compile_rule`) creates
a concept from a single positive example plus negative examples.

---

## Block 3 — Thought Copy: thinking without touching reality

### Purpose

Deep-copy the world so candidate actions can be projected ahead without
mutating the real state.

### Key types

**`core/copy.py` — `WorldState`, `copy_world`, `ConflictResolver`**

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
```

```python
def copy_world(world, new_world_id=None) -> WorldState
```
Independent deep copy with a new world ID and `parent_world_id` link. The
original is never mutated.

```python
@dataclass
class ConflictResolution:
    feasible: bool
    conflicts: list[ConflictEvent]
    confidence_penalty: float = 0.0

class ConflictResolver:
    def register_rule(self, name, predicate) -> None
    def resolve(self, world, candidate, agent_id=None) -> ConflictResolution
```

The resolver is domain-neutral: each domain registers its own conflict
predicates via `DomainProfile.conflict_rules`. The core contains no built-in
conflict rules. Hardening caps objects per world copy
(`MAX_OBJECTS_PER_WORLD = 100000`) and conflict rules (`MAX_CONFLICT_RULES =
4096`).

**`core/relations.py` — `derive_relations`**

```python
def derive_relations(world, profile=None) -> dict[str, dict[str, list[str]]]
```

Computes derived relations between objects
`{object_id: {relation_name: [target_id, ...]}}`. Built-in relations (from
`CORE_RELATIONS`) include things like `same_agent`, `attached_to`. Profile
predicates extend or override. Results are deterministically sorted.

### The Thought Copy cycle

For each candidate action:

1. `copy_world(world)` → a private scratch copy (`Thought Copy`).
2. Apply the candidate to the copy (domain's `apply_candidate`).
3. Optionally project further ahead (opponent replies, time passing) up to
   the engine `horizon`.
4. Evaluate constraints and costs on the copy.
5. Discard the copy. The real world is untouched.

This is what makes ANYA's reasoning **spatiotemporal**: it thinks about what
*would* happen if it took an action, before deciding whether to take it.

---

## Block 4 — Thought Engine: the decision loop

### Purpose

Given a world and a profile, decide what to do and explain why.

### Key types

**`core/engine.py` — `ThoughtEngine`, `EngineConfig`, `Candidate`,
`DecisionTrace`, `WorkingMemory`, `UnknownPolicy`**

```python
@dataclass
class Candidate:
    action_id: str
    schema: str
    parameters: dict
    agent_id: str
    feasible: bool = True
    rejection_reason: str | None = None
    cost: float = 0.0
    recognition_confidence: float = 1.0
    feasibility_confidence: float = 1.0
    projection_confidence: float = 1.0
    ...
    def sort_key(self) -> tuple   # (feasible first, violation, cost, action_id)
    def to_trace(self) -> dict
```

```python
@dataclass
class DecisionTrace:
    trace_id: str
    timestamp: float
    domain: str
    snapshot_id: str
    world_state_hash: str
    mode: str
    candidates: list[dict]
    selected: str | None = None
    reason: str = ""
    fail_safe: dict = field(default_factory=dict)
    budget: dict = field(default_factory=dict)
    ...
    def to_dict(self) -> dict
```

```python
class EngineConfig:
    abandonment_threshold: float = 0.8
    max_projections: int = 1000
    working_memory_capacity: int = 7
    candidate_cap: int = 64
    horizon: int = 2
    beam_width: int = 4
    budget_ms: float | None = None
    ...
```

```python
class ThoughtEngine:
    def __init__(self, profile, memory, config=None, resolver=None)
    def decide(self, world, profile=None, trace_id="trace_0",
               context_facts=None) -> dict
```

Constants: `WORKING_MEMORY_CAPACITY = 7`, `CANDIDATE_CAP = 64`,
`ACTIVATION_DECAY = 0.5`, `MAX_HOPS = 3`,
`DEFAULT_ABANDONMENT_THRESHOLD = 0.8`, `DEFAULT_MAX_PROJECTIONS = 1000`.

**`core/goal.py` — `Goal`, `GoalStack`**

Goals rank feasible candidates and drive mode/trace summaries. They never
override a hard constraint (Section 13.6).

**`core/constraint.py` — `Constraint`, evaluation, aggregation**

A constraint is a deterministic predicate returning a violation in [0, 1].
Hard violations filter candidates; soft violations add weighted cost.

**`core/mode.py` — `Mode`, `mode_graph`, `reachable_modes`**

Mode graphs and deterministic fallback traversal.

**`core/policy.py` — `AgentModel`, `derive_intentions`**

Classical, auditable prediction of other agents' actions.

### The nine-step decision cycle (`ThoughtEngine.decide`)

1. **Context facts** — Apply incoming context facts on a Thought Copy only.
2. **Working memory admission** — Admit objects by salience (capacity 7; ego
   and goal-relevant objects are pinned).
3. **Candidate generation** — Call the domain's `generate_candidates`; apply
   static precondition pruning (cap 64 candidates).
4. **Associative chaining** — Spread activation through the memory index
   (decay 0.5, max 3 hops) to surface relevant past episodes.
5. **Mode traversal** — Walk the mode graph from the current mode, trying
   fallbacks if no feasible candidate exists.
6. **Projection** — For each candidate, project on a Thought Copy, predicting
   other agents via the profile's policy hooks, consulting memory at each
   projected step.
7. **Constraint & cost evaluation** — Hard constraints filter; soft
   constraints add weighted cost. Conflict events and the unknown policy are
   applied.
8. **Selection** — Lexicographic key: feasibility, total violation, cost,
   action_id.
9. **Trace & episode** — Emit a `DecisionTrace` and store an `Episode` in
   memory.

If no feasible candidate exists in any mode and the budget is not exhausted,
the domain's fail-safe hook is invoked (e.g. chess `game_over`, maze
`freeze_at_position`, AV `controlled_stop`).

### Candidate ranking

Candidates are sorted by this tuple (lower is better):

```
(0 if feasible else 1,   # feasible candidates first
 round(total_violation, 6),
 round(cost, 6),
 action_id)               # deterministic tie-break by name
```

### Related Block 4 modules

- `core/goal.py` — `Goal` records (id, description, priority, deadline,
  status) and `GoalStack` (ranked active goals with `push`, `decompose`,
  `mark`, `top`, `summary`).
- `core/constraint.py` — `Constraint` records (id, category, predicate,
  weight, hard, enabled, source, description, applies_to) plus
  `evaluate_constraint`, `resolve_violation`, `aggregate_violations`,
  `constraint_applies`, `constraint_is_enabled`, `precedence_order`.
- `core/mode.py` — `Mode` records plus `validate_mode`, `mode_graph`,
  `reachable_modes`, `mode_constraint_ids`.
- `core/policy.py` — `AgentObservation`, `StrategyShift`, `AgentModel` with
  `predict(...)`, and `derive_intentions(...)`. Prediction: exact pattern →
  most frequent action; optional near pattern (confidence × 0.8); fallback →
  most frequent overall or supplied predictor; exploration while
  `step < exploration_until`. Two consecutive mistakes log a strategy shift
  and enter a short exploration window.

---

## Block 5 — Memory & Teaching: remembering and learning

### Purpose

Remember episodes, cluster unknowns, learn simple patterns, accept one-shot
human rules, and persist everything.

### Key types

**`core/memory.py` — `Episode`, `AssociativeIndex`, `UnknownBucket`,
`MemorySystem`**

`Episode` records one decision cycle (world before/after, actions,
observations, outcome). `AssociativeIndex` indexes episodes by
`(key_type, key_value)` pairs for spread activation (decay 0.5, max 3 hops,
threshold 0.2). `UnknownBucket` clusters unrecognized objects by signature
distance (leader clustering, `radius = 0.2`). `MemorySystem` ties it all
together: `add_episode`, `observe`, `predict_action`, `query_memory`,
`add_to_bucket`, `stats`.

**`core/teacher.py` — `compile_rule`**

Parses a structured rule language into a `RuleAST`, validates against
positive/negative examples, creates a `Concept`. No `eval`, no `exec`, no
dynamic imports, no LLM. The compiled rule is stored as JSON AST nodes and
evaluated by a deterministic interpreter.

**`core/learner.py` — autonomous learning**

Mines the episode corpus with classical counting and grouping. Feature tuples:
`(concept_set, relation_pattern, action_schema_sequence, outcome)`. Groups
must meet a support threshold and differ from baseline success by at least 0.2.
Validated on chronological 80/20 split. Failure-correlated patterns become
hazards/warnings — never object classes. No gradients, neural networks,
embeddings, or LLMs.

**`core/persistence.py` — atomic save/load**

Atomic writes (temp file + fsync + rename) with corruption detection,
quarantine, backup, and migration for books, worlds, episodes, traces,
agents, unknown buckets, and rejected hypotheses.

**`core/errors.py` — error hierarchy**

`ANYAError`, `ConceptError`, `TeacherError`, `PerceptionError`, `PluginError`,
`FailSafeRequired`, `ProjectionError`, `EngineError`, `PersistenceError`,
`CorruptionError`.

### Unknown Bucket

When an object matches no concept, it goes into the `UnknownBucket`. Similar
unknowns cluster together (leader clustering by signature distance). Once a
cluster has enough members (`ready_for_teaching = 3`), it is "ready for
teaching" — a human can teach it a name and rule in one shot (the terrain
demo does exactly this for "mountain"). Clusters can also be `proposed`
(auto-propose at `auto_propose = 50` with low variance) or `taught` /
`archived`.

### Learning (classical only)

The learner groups episodes by feature tuples. Groups must meet a support
threshold and differ from baseline success rate by at least 0.2. Patterns are
validated on a chronological 80/20 split (precision, recall, support).
Promoted to provisional concepts or warning constraints. Failure-correlated
patterns become hazards/warnings — never object classes.

---

## Domain profile — the single extension point

Every domain supplies one `DomainProfile` (`core/profile.py`). It is the only
place domain-specific code touches the core. The core reads only these fields
and hooks:

| Field | Meaning |
|-------|---------|
| `name` | Domain identifier |
| `state_schema` | Which fields of `domain_state` are canonical |
| `state_space` | `metric`, `grid`, `graph`, `symbolic`, `custom` |
| `time_kind` | `continuous`, `discrete`, `event` |
| `signature_channels` | Named vector channels for recognition |
| `action_schemas` | What actions the domain supports |
| `conflict_rules` | Domain-registered conflict predicates |
| `modes` | Mode table (normal, explore, cautious, ...) |
| `constraints` | Hard and soft constraints |
| `fail_safe` | Hook invoked when no candidate works |
| `configuration` | Weights, thresholds, unknown policy |

Optional hooks (defaults are no-ops): `make_book`, `make_world`,
`generate_candidates`, `apply_candidate`, `evaluate_candidate`,
`find_at_risk`, `fallback_modes`, `invoke_fail_safe`, `active_agent_ids`,
`predict_agent_action`, `is_terminal`, `constraint_is_hard`,
`conflict_is_hard`, `goal_deadline_exceeded`, `canonical_state`.

`CANONICAL_PRIMITIVES = {"move", "rotate", "scale", "stop", "attach",
"detach", "insert", "mode_switch"}`. Custom primitives use the `custom:`
prefix. `validate_action_schema` rejects unknown primitives.

`validate_mode` checks mode records and transition targets.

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
core/teacher.py       ← compile_rule (Block 5) → uses book, Object
core/learner.py       ← episode mining (Block 5) → uses memory
core/persistence.py   ← save/load (Block 5) → uses all records
core/errors.py        ← exception hierarchy (used everywhere)
```

The engine imports from all other core modules but never imports a domain.
Domains import only from `core/` and their own `domains/<name>/` package.

## Where to go next

- `03_core_reference.md` — exact class/function signatures for every `core/`
  module.
- `04_building_a_domain.md` — step-by-step guide to writing a new domain.
- `05_chess_example.md` / `06_maze_example.md` / `07_terrain_example.md` —
  worked walkthroughs.
- `08_glossary.md` — plain-English definitions.

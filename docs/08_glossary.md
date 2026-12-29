> Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
> This program is free software: you can redistribute it and/or modify
> it under the terms of the GNU General Public License as published by
> the Free Software Foundation, either version 3 of the License, or
> (at your option) any later version.
# 08 — Glossary

Plain-English definitions of ANYA terms, for readers with no AI background.
Terms are grouped alphabetically by their first letter. Each entry includes
the module where it's defined.

---

## A–E (Terms starting with A through E)

**Action schema** — A description of one thing a domain can do (e.g. "move a
piece", "stop a vehicle", "place a mark"). It names the action, its
parameters, preconditions, effects, and cost. Defined in `core/profile.py`
(`ActionSchema`).

**Agent** — An entity that acts in the world (e.g. the chess side to move,
the maze agent, the AV ego vehicle). Objects carry an `agent_id` when they
belong to an agent.

**Alpha-beta / minimax** — A classic game-tree search technique. **Forbidden**
in ANYA. ANYA decides by constraint evaluation on Thought Copies, not by
searching a game tree.

**Amode** — (See "Mode"). A regime a domain operates in.

**Amodal** — Working across modalities — text (FEN strings), grids (mazes),
contours (terrain/AV). ANYA does not depend on
vision, audio, or any single sensory modality.
**Associative index** — A memory index that maps episodes to searchable keys
(mode, outcome, action, concept, signature) and supports spread activation.
Defined in `core/memory.py` (`AssociativeIndex`).

**AV** — Autonomous vehicle. A reference domain on `master` under
`domains/av/`.

**Candidate** — One possible action the engine is considering. Carries
`action_id`, `schema`, `parameters`, `agent_id`, `feasible`, `cost`,
`total_violation`, and confidence scores. Defined in `core/engine.py`
(`Candidate`).

**Canonical primitives** — The eight action primitives ANYA supports:
`move`, `rotate`, `scale`, `stop`, `attach`, `detach`, `insert`, `mode_switch`.
Custom primitives use the `custom:` prefix. Defined in `core/profile.py`
(`CANONICAL_PRIMITIVES`).

**Concept** — A named idea that ANYA can recognize (e.g. "white_pawn",
"wall", "mountain", "collision"). Carries name, version, status, signature
templates, properties, allowed actions, and rules. Defined in `core/book.py`
(`Concept`).

**Concept layer** — A version of a concept at a particular level of
generalisation. Layer 0 is the human-written rule (specific objects). Layers
1+ are ANYA's deduced generalisations (variables + shared supertypes).
Tracked via `layer_index`, `parent_concept`, `concept_chain`, and `layer`
fields on `Concept`. Defined in `core/book.py`.

**Deduced concept** — A concept proposed by ANYA's inductive generalisation
engine rather than written directly by a human. Marked `layer="deduced"` and
`proposed_by="induction"`. Starts as `provisional` until a human reviews and
promotes it.

**Inductive generalisation** — Deterministic attribute-based deduction:
given multiple taught instances, ANYA generalises specific object names to
variables (`obj_1`, `obj_2`, …), promotes concrete classes to shared
supertypes (`ball`, `wall` → `rigid_body`), and captures spatiotemporal
relations across time steps. Uses multi-example Least General Generalisation
(LGG) with negative example refinement. Defined in `core/generalize.py`.
Not neural learning — no embeddings, no gradients, no backpropagation.

**Least General Generalisation (LGG)** — The most specific description that
covers all positive instances while excluding negatives. Computed per-attribute:
a feature is kept only if identical across all positives; features that vary
are dropped (generalised to "any").

**Negative refinement** — After LGG, negative instances are checked against
the generalised rule. Features present in negatives but not in the positive
LGG become `must_not` constraints to exclude those negatives.

**Structural alignment** — Mapping object roles across multiple taught
instances by shared supertype, attributes, and relation patterns (e.g.
`ball` in instance 1 aligns with `car` in instance 2 as both `obj_1`).

**Runtime induction** — Inductive generalisation triggered during the Thought
Engine's projection step when two agents interact (ego + opponent). Opt-in via
`EngineConfig.enable_inductive_generalisation` (default `False`). Bounded by
`max_induction_layers` and `induction_budget_ms`, deduplicated per decision
cycle. Induced concepts with no executable rule are logged as
`unruled_concept` discrepancies but never acted upon.

**Layer cap** — The maximum induced deduction layer index
(`max_induction_layers`, default 3; `0` disables runtime induction). Prevents
unbounded deduction chains; `deduce_from()` raises `ValueError` beyond the cap
and runtime induction returns `reason="layer_cap"`.

**Induction budget** — Wall-clock time budget (`induction_budget_ms`) for all
inductions in one decision cycle. When exhausted, no further inductions run
in that cycle.

**Unruled concept** — An induced concept with no `human_rule` and no
`recognizer_spec`. Logged as a discrepancy (severity: info) but not acted
upon; never becomes an active constraint until a human writes a rule and
promotes it.

**Concept chain** — The full lineage of a concept from its human-created
root through all deduced layers (e.g. `["COLLISION", "COLLISION", "COLLISION"]`).
Stored in `Concept.concept_chain`.

**Composition role map** — Optional `composition.parameters.role_map`
(`{base_name: {base_role: bound_role}}`) used by `evaluate_concept_chain()`
to evaluate base concepts whose local object roles differ from the shared
bound-object names (e.g. mapping a base `obj_1` to global `obj_3`).

**Thought-Copy deduction** — Deduction recorded inside `WorldState.deductions`
during projection when `EngineConfig.enable_thought_deductions=True`.
Isolated per Thought Copy by `copy_world()` and persisted in world snapshots.
Only `active` and `provisional` concepts are evaluated; `provisional` matches
are read-only observations, and only `active` (human-promoted) concepts invoke
`DomainProfile.apply_deduction_effect()` to update the projected world.
Binding enumeration is capped by `EngineConfig.max_deduction_bindings`.

**Auto-composition** — Automatic proposal of `provisional` `AND` composed
concepts from pairs of distinct non-composed concepts that matched in the same
thought step and share at least one object ID (`compose_concepts_from_matches()`,
opt-in via `EngineConfig.enable_auto_composition`). During projection proposals
are trace-only (each carries a serializable `definition`) and never mutate the
shared `ObjectBook`; direct helper calls keep `add_to_book=True` by default.
Deduplicated by canonical `(bases, role_map)` and never self-promotes.

**Concept lifecycle** — The states a concept passes through:
`active` (usable for recognition), `provisional` (tentatively usable),
`disputed` (two concepts matched too closely), `retired` (no longer used).
Defined in `core/book.py`.

**Conflict event** — A record of two projected actions conflicting (e.g. two
pieces moving to the same square). Contains rule name, reason, objects,
values, and severity (`hard`/`soft`). Defined in `core/copy.py`
(`ConflictEvent`).

**Conflict resolver** — Detects conflicts between projected actions and world
state. Domain-neutral; each domain registers its own conflict predicates.
Defined in `core/copy.py` (`ConflictResolver`).

**Context facts** — External inputs (weather, traffic light state, protest
zones) injected into the decision cycle before projection. Applied on a
Thought Copy only; never mutate the real world.

**DecisionTrace** — The explainable record of one decision cycle: what was
considered, what was rejected, what was selected, and why. Every decision
emits one. Defined in `core/engine.py` (`DecisionTrace`).

**Discrepancy** — A case where ANYA's output disagreed with observed reality
or human expectation (misclassification, wrong prediction, rejected rule,
fail-safe, human-flagged decision, or an induced concept with no executable
rule). Logged for human review; never used to change behavior automatically.
See Foundation §9.7.

**Discrepancy log** — Append-only log (`data/discrepancies.jsonl`) of
discrepancies linked to episodes and DecisionTraces, so a human can retrain
the system by editing domain code or teaching concepts.

**Domain** — A problem area ANYA can operate in: chess, maze, AV, tic-tac-toe,
terrain.

**Domain profile** (`DomainProfile`) — The single extension point for a domain.
It tells the core the domain's name, state space, time kind, actions,
constraints, modes, and hooks. The core never imports a domain; it only reads
the profile. Defined in `core/profile.py` (`DomainProfile`).

**Domain state** — The `domain_state` dict on an `Object`, holding
domain-specific fields (symbol, color, square, position, speed, ...).

**Embedding** — A learned vector representation. **Forbidden** in ANYA.

**Episode** — A record of one decision cycle stored in memory: world before,
world after, actions, observations, outcome. Defined in `core/memory.py`
(`Episode`).

---

## F–L (Terms starting with F through L)

**Fail-safe** — The hook a domain invokes when no feasible candidate exists
in any mode (e.g. chess `game_over`, maze `freeze_at_position`, AV
`controlled_stop`).

**FEN** — Forsyth–Edwards Notation, a standard text representation of a chess
position. ANYA's chess reader parses FEN into piece objects.

**FailSafeRequired** — Error raised by the reader registry after three
consecutive degraded/failed frames (Section 9.9). Defined in `core/errors.py`.

**Fourier descriptors** — Classical shape features from a contour's frequency
spectrum. 16 values, part of the 41-value shape signature channel. No neural
network. Defined in `core/signature.py`.

**Hard constraint** — A constraint whose violation makes a candidate
infeasible (filtered out). Contrast with soft constraint. Defined in
`core/constraint.py` (`Constraint`, `hard=True`).

**Horizon** — How many steps ahead the engine projects each candidate
(default 2). Defined in `core/engine.EngineConfig`.

**Hu moments** — Classical shape-invariant features (7 values). Part of the
41-value shape signature channel. Defined in `core/signature.py`.

**Human retraining** — The human-in-the-loop improvement process: review the
discrepancy log, edit domain code or teach a concept with `compile_rule()`,
replay the linked episode/trace, and mark the discrepancy resolved. ANYA never
updates its behavior from the log automatically.

**Kinematic projection** — Projecting an object's position forward by
`velocity × dt`. Used to advance time on a Thought Copy without explicit
action candidates. Defined in `core/copy.py` (`project_kinematics`,
`apply_kinematic_projection`).

**LLM** — Large language model. **Forbidden** in ANYA. ANYA never parses
free-form prose and never calls a language model.

---

## M–P (Terms starting with M through P)

**MatchResult** — The output of `ObjectBook.classify()`: `MATCH`,
`UNKNOWN`, or `DISPUTED`, plus the matched concept and confidence.
Defined in `core/book.py` (`MatchResult`).

**MemorySystem** — Ties together episodes, associative index, agent models,
and Unknown Bucket. Provides `add_episode`, `observe`, `predict_action`,
`query_memory`, `add_to_bucket`, `stats`. Defined in `core/memory.py`
(`MemorySystem`).

**Mode** — A regime a domain operates in (normal, explore, cautious,
emergency_stop, recovery). Modes form a graph with allowed transitions.
Defined in `core/mode.py` (`Mode`).

**Mode graph** — The directed graph of modes and their allowed transitions.
Validated by `mode_graph()`, traversed by `reachable_modes()`. Defined in
`core/mode.py`.

**Neural network** — **Forbidden** in ANYA. All reasoning is classical and
rule-based.

**Object** — The universal record ANYA uses for every entity in the world.
Holds id, class_name, domain_state, signature, space, kinematics, relations,
salience, confidence, and more. Defined in `core/object.py` (`Object`).

**Object Book** — The book of known concepts. Classifies perceived objects
against concepts (MATCH / UNKNOWN / DISPUTED). Defined in `core/book.py`
(`ObjectBook`).

**Opening book** — A precomputed library of opening moves. **Forbidden** in
ANYA.

**Perception plugin** — A plugin that converts raw input (FEN, maze array,
contours) into `Object` records. Defined in `core/reader.py`
(`PerceptionPlugin`).

**Perception result** — The output of a reader: frame id, timestamp, objects,
degraded flag, errors. Defined in `core/reader.py` (`PerceptionResult`).

**Policy** — Classical prediction of other agents' actions based on past
observations (most frequent action, near-pattern fallback, exploration). No
learned weights. Defined in `core/policy.py` (`AgentModel`).

**Projection** — Running a candidate forward on a Thought Copy to see what
would happen. The engine projects each candidate ahead (horizon controls how
far).

**Reader registry** — Validates and tracks reader plugins, counts failures,
and raises `FailSafeRequired` after three consecutive failures. Defined in
`core/reader.py` (`ReaderRegistry`).

---

## Q–Z (Terms starting with Q through Z)

**Salience** — A score used to admit objects to working memory (capacity 7;
ego and goal-relevant objects are pinned). Higher salience = more likely to
be in working memory.

**Signature** — A fixed-length numeric vector describing an object's appearance
or motion (shape, movement, acceleration channels). Used for recognition.
Defined in `core/signature.py`.

**Signature channel** — One named signature vector (e.g. "shape" with 41
values) with a length, extractor, metric, and weight. Defined in
`core/profile.py` (`SignatureChannel`).

**Soft constraint** — A constraint whose violation adds weighted cost rather
than filtering the candidate. Contrast with hard constraint. Defined in
`core/constraint.py` (`Constraint`, `hard=False`).

**Space** — The first element of ANYA's domain ordering: what the world is
made of (squares, grid cells, lanes, slots).

**Spatiotemporal** — Reasoning about both space (where things are) and time
(what happens next). ANYA projects candidates forward in time on Thought
Copies.

**State hash** — A content-addressed hash of a world state, used for change
detection and cache keys. Excludes derived/volatile data, including
`WorldState.deductions`. Defined in `core/signature.py` (`state_hash`).

**Thought Copy** — A private deep copy of the world used to project
candidates without touching reality. Defined in `core/copy.py` (`copy_world`).

**Thought Engine** (`ThoughtEngine`) — The decision loop: admit to working
memory, generate candidates, project ahead, evaluate constraints, pick the
best, emit a trace. Defined in `core/engine.py` (`ThoughtEngine`).

**Thought Copy horizon** — How many steps ahead the engine projects each
candidate (default 2). Defined in `core/engine.EngineConfig`.

**Transposition table** — A cache of searched game positions. **Forbidden** in
ANYA.

**Unknown Bucket** — Clusters objects that match no known concept, so they
can be taught later. Defined in `core/memory.py` (`UnknownBucket`).

**Working memory** — The small set of objects (capacity 7) the engine is
actively reasoning about in a decision cycle. Defined in `core/engine.py`
(`WorkingMemory`).

---

## Module reference

| Module | Key classes | Key functions |
|--------|------------|---------------|
| `core/object.py` | `Object` | `_cap_mapping` |
| `core/profile.py` | `SignatureChannel`, `ActionSchema`, `ConflictRule`, `DomainProfile` | `validate_action_schema`, `canonicalize_value`, `canonical_state` |
| `core/reader.py` | `PerceptionResult`, `PerceptionPlugin`, `ReaderRegistry` | — |
| `core/signature.py` | — | `build_visual_signature`, `combined_confidence`, `state_hash`, `action_hash`, `extract_shape_signature`, `extract_movement_signature`, `extract_acceleration_signature` |
| `core/tracking.py` | `Track`, `Tracker` | — |
| `core/book.py` | `Concept`, `MatchResult`, `ObjectBook` | `concept_snapshot` |
| `core/copy.py` | `WorldState`, `ConflictEvent`, `ConflictResolution`, `ConflictResolver` | `copy_world`, `project_kinematics`, `apply_kinematic_projection` |
| `core/relations.py` | — | `derive_relations` |
| `core/engine.py` | `UnknownPolicy`, `WorkingMemory`, `Candidate`, `DecisionTrace`, `EngineConfig`, `ThoughtEngine`, `WorkingState` | `decide` |
| `core/goal.py` | `Goal`, `GoalStack` | `goal_sort_key` |
| `core/constraint.py` | `Constraint` | `evaluate_constraint`, `resolve_violation`, `aggregate_violations`, `precedence_order` |
| `core/mode.py` | `Mode` | `validate_mode`, `mode_graph`, `reachable_modes`, `mode_constraint_ids`, `mode_action_schemas` |
| `core/policy.py` | `AgentObservation`, `StrategyShift`, `AgentModel` | `predict`, `derive_intentions` |
| `core/memory.py` | `Episode`, `UnknownCluster`, `UnknownBucket`, `MemorySystem`, `AssociativeIndex`, `Discrepancy`, `DiscrepancyLog` | `signature_distance`, `query_memory` |
| `core/teacher.py` | `Predicate`, `RuleAST`, `TeacherError` | `compile_rule`, `parse_rule`, `match_rule_against_object`, `match_rule_spec`, `teach_instance`, `deduce_from` |
| `core/generalize.py` | `InstanceDescriptor` | `extract_instance_descriptor`, `extract_object_descriptor`, `align_instances`, `generalise_from_multiple`, `generalise_instance`, `refine_concept`, `match_concept_against_objects`, `concept_has_executable_rule`, `evaluate_concept_chain`, `compose_concepts_from_matches`, `log_unruled_concept`, `induce_from_interaction` |
| `core/persistence.py` | — | `save_book`, `load_book`, `save_world`, `load_world`, `append_trace`, `load_traces`, `append_episode`, `load_episodes`, `append_discrepancy`, `load_discrepancies`, `enter_safe_mode`, `acknowledge_safe_mode`, `is_safe_mode` |
| `core/errors.py` | `AnyaError`, `PerceptionError`, `ConceptError`, `PersistenceError`, `ProjectionError`, `PluginError`, `FailSafeRequired` (plus `TeacherError` in `core/teacher.py`) | — |

---

## Branch terms

**`master`** — The main (and only) branch. Contains the core, all docs and
domains (chess, maze, AV, tic-tac-toe), the corridor/terrain/deduction demos,
the optional visualisers, and the full test suite.

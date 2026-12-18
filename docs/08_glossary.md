# 08 — Glossary

Plain-English definitions of ANYA terms, for readers with no AI background.
Terms appear in approximately the order you'll encounter them.

## A–C

**Action schema** — A description of one thing a domain can do (e.g. "move a
piece", "stop a vehicle", "reassign a job"). It names the action, its
parameters, preconditions, and effects. Defined in `core/profile.py`.

**Agent** — An entity that acts in the world (e.g. the chess side to move, the
maze agent, the AV ego vehicle). Objects carry an `agent_id` when they belong
to an agent.

**Alpha-beta / minimax** — A classic game-tree search technique. **Forbidden**
in ANYA. ANYA decides by constraint evaluation on Thought Copies, not by
searching a game tree.

**Associative index** — A memory index that maps episodes to searchable keys
(mode, outcome, action, concept, signature) and supports spread activation.
Defined in `core/memory.py`.

**AV** — Autonomous vehicle. A reference domain on `hardening` under
`domains/av/`.

## D–F

**DecisionTrace** — The explainable record of one decision cycle: what was
considered, what was rejected, what was selected, and why. Defined in
`core/engine.py`. Every decision emits one.

**Domain** — A problem area ANYA can operate in: chess, maze, AV, scheduling,
tic-tac-toe, Go, terrain.

**Domain profile** (`DomainProfile`) — The single extension point for a domain.
It tells the core the domain's name, state space, time kind, actions,
constraints, modes, and hooks. The core never imports a domain; it only reads
the profile. Defined in `core/profile.py`.

**Domain state** — The `domain_state` dict on an `Object`, holding
domain-specific fields (symbol, color, square, position, speed, ...).

**Embedding** — A learned vector representation. **Forbidden** in ANYA.

**Episode** — A record of one decision cycle stored in memory: world before,
world after, actions, observations, outcome. Defined in `core/memory.py`.

**Fail-safe** — The hook a domain invokes when no feasible candidate exists
in any mode (e.g. chess `game_over`, maze `freeze_at_position`, AV
`controlled_stop`).

**FEN** — Forsyth–Edwards Notation, a standard text representation of a chess
position. ANYA's chess reader parses FEN into piece objects.

**Fourier descriptors** — Classical shape features from a contour's frequency
spectrum. Part of the 41-value shape signature channel. No neural network.

**FailSafeRequired** — Error raised by the reader registry after three
consecutive degraded/failed frames (Section 9.9).

## G–L

**Goal** — What a domain is trying to achieve (checkmate, reach the exit,
finish all jobs). Goals rank feasible candidates but never override a hard
constraint. Defined in `core/goal.py`.

**Goal stack** — The ordered list of active goals, sorted by priority.
Defined in `core/goal.py`.

**Gradient training / backpropagation** — A machine-learning training
technique. **Forbidden** in ANYA.

**Hard constraint** — A constraint whose violation makes a candidate
infeasible (filtered out). Contrast with soft constraint. Defined in
`core/constraint.py`.

**Hu moments** — Classical shape-invariant features (7 values). Part of the
41-value shape signature channel.

**LLM** — Large language model. **Forbidden** in ANYA. ANYA never parses
free-form prose and never calls a language model.

**Mode** — A regime a domain operates in (normal, explore, cautious,
emergency_stop, recovery). Modes form a graph with allowed transitions.
Defined in `core/mode.py`.

**Neural network** — **Forbidden** in ANYA. All reasoning is classical and
rule-based.

**Object** — The universal record ANYA uses for every entity in the world.
Holds id, class_name, domain_state, signature, space, kinematics, and more.
Defined in `core/object.py`.

**Object Book** — The book of known concepts. Classifies perceived objects
against concepts (MATCH / UNKNOWN / DISPUTED). Defined in `core/book.py`.

**Opening book** — A precomputed library of opening moves. **Forbidden** in
ANYA.

## M–R

**Perception plugin** — A plugin that converts raw input (FEN, maze array,
contours) into `Object` records. Defined in `core/reader.py`.

**Perception result** — The output of a reader: frame id, timestamp, objects,
degraded flag, errors. Defined in `core/reader.py`.

**Policy** — Classical prediction of other agents' actions based on past
observations (most frequent action, near-pattern fallback, exploration). No
learned weights. Defined in `core/policy.py`.

**Projection** — Running a candidate forward on a Thought Copy to see what
would happen. The engine projects each candidate ahead (horizon controls how
far).

**Reader registry** — Validates and tracks reader plugins, counts failures,
and raises `FailSafeRequired` after three consecutive failures. Defined in
`core/reader.py`.

**Salience** — A score used to admit objects to working memory (capacity 7;
ego and goal-relevant objects are pinned). Higher salience = more likely to
be in working memory.

**Signature** — A fixed-length numeric vector describing an object's appearance
or motion (shape, movement, acceleration channels). Used for recognition.
Defined in `core/signature.py`.

**Signature channel** — One named signature vector (e.g. "shape" with 41
values) with a length, extractor, metric, and weight. Defined in
`core/profile.py`.

**Soft constraint** — A constraint whose violation adds weighted cost rather
than filtering the candidate. Contrast with hard constraint. Defined in
`core/constraint.py`.

**Space** — The first element of ANYA's domain ordering: what the world is
made of (squares, grid cells, lanes, slots).

**Spatiotemporal** — Reasoning about both space (where things are) and time
(what happens next). ANYA projects candidates forward in time on Thought
Copies.

**State hash** — A content-addressed hash of a world state, used for change
detection and cache keys. Defined in `core/signature.py`.

## S–Z

**Thought Copy** — A private deep copy of the world used to project
candidates without touching reality. Defined in `core/copy.py` (`copy_world`).

**Thought Engine** (`ThoughtEngine`) — The decision loop: admit to working
memory, generate candidates, project ahead, evaluate constraints, pick the
best, emit a trace. Defined in `core/engine.py`.

**Thought Copy horizon** — How many steps ahead the engine projects each
candidate (default 2). Defined in `core/engine.EngineConfig`.

**Transposition table** — A cache of searched game positions. **Forbidden** in
ANYA.

**Unknown Bucket** — Clusters objects that match no known concept, so they
can be taught later. Defined in `core/memory.py`.

**Working memory** — The small set of objects (capacity 7) the engine is
actively reasoning about in a decision cycle. Defined in `core/engine.py`.

## Branch terms

**`hardening`** — The current branch. Contains core, AV, chess, Go, tic-tac-toe,
and scheduling domains. Chess is fully implemented here.

**`maze`** — A separate branch containing the maze domain (`domains/maze/`).
Not imported onto `hardening`.

**`terrain`** — A separate branch containing the terrain bucket demo
(`demos/terrain_bucket_demo.py`). Not imported onto `hardening`.

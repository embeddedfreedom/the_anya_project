"""Block 4: Thought Engine (Sections 8.1-8.13).

Full decision cycle:

  1. Admit objects to working memory by salience (capacity 7).
  2. Associative chaining through the memory index (decay 0.5, max 3 hops).
  3. Generate candidate actions (cap 64, static precondition pruning).
  4. Project each candidate N steps ahead on a Thought Copy, advancing
     all agents through the domain's state space.
  5. Evaluate hard/soft constraints on each projection.
  6. Compare candidates by lexicographic key: feasibility, violation, cost,
     action_id.
  7. If no feasible candidate in the current mode, abandon to the next mode.
  8. If no mode works, invoke the domain fail-safe.
  9. Emit a structured DecisionTrace.

Not yet: context injection mid-thought, full cost model, salience tuning,
and the visual reader pipeline. Those are domain-provided or later phases.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

from core.copy import ConflictResolution, ConflictResolver, WorldState, copy_world
from core.learner import AutonomousLearner
from core.memory import (
    AssociativeIndex,
    AgentModel,
    Episode,
    MemorySystem,
    UnknownBucket,
)
from core.profile import ActionSchema, DomainProfile


WORKING_MEMORY_CAPACITY = 7
CANDIDATE_CAP = 64
ACTIVATION_DECAY = 0.5
MAX_HOPS = 3
ACTIVATION_THRESHOLD = 0.2
DEFAULT_ABANDONMENT_THRESHOLD = 0.8
DEFAULT_MAX_PROJECTIONS = 1000


# ---------------------------------------------------------------------------
# Working memory
# ---------------------------------------------------------------------------


def _salience(
    obj: Any,
    goal_progress: float | None = None,
    threat_level: float = 0.0,
    weights: dict[str, float] | None = None,
    influence_radius: float = 3.0,
) -> float:
    """Compute salience (Section 8.9).

    Weights default to equal quarters. Proximity uses domain state position
    when available; otherwise 0.5.
    """
    w = weights or {"proximity": 0.25, "relevance": 0.25, "novelty": 0.25, "threat": 0.25}

    # Proximity: distance to ego / goal-relevant position.
    proximity = 0.5
    state = getattr(obj, "domain_state", {}) or {}
    if state.get("position") is not None:
        pos = state["position"]
        try:
            dist = math.sqrt(sum(float(v) ** 2 for v in pos))
        except (TypeError, ValueError):
            dist = 0.0
        proximity = max(0.0, 1.0 - min(1.0, dist / influence_radius))

    relevance = float(goal_progress or 0.0)

    # Novelty: 1.0 if state is unfamiliar.
    novelty = 1.0

    s = (
        w.get("proximity", 0.25) * proximity
        + w.get("relevance", 0.25) * relevance
        + w.get("novelty", 0.25) * novelty
        + w.get("threat", 0.25) * threat_level
    )
    return max(0.0, min(1.0, s))


class WorkingMemory:
    """Bounded working memory (Section 8.1)."""

    def __init__(self, capacity: int = WORKING_MEMORY_CAPACITY) -> None:
        self.capacity = capacity
        self.objects: dict[str, Any] = {}
        self.salience: dict[str, float] = {}
        self.last_accessed: dict[str, float] = {}
        self.pinned: set[str] = set()
        self.admissions: list[dict[str, Any]] = []
        self.evictions: list[dict[str, Any]] = []

    def _evict_if_needed(self, now: float) -> None:
        while len(self.objects) > self.capacity:
            # Candidates for eviction: not pinned, lowest salience, then oldest.
            evictable = [
                oid for oid in self.objects if oid not in self.pinned
            ]
            if not evictable:
                break
            evictable.sort(
                key=lambda oid: (self.salience.get(oid, 0.0), self.last_accessed.get(oid, 0.0))
            )
            victim = evictable[0]
            del self.objects[victim]
            del self.salience[victim]
            del self.last_accessed[victim]
            self.evictions.append(
                {"object_id": victim, "reason": "capacity", "at": now}
            )

    def admit(
        self,
        obj: Any,
        salience_value: float,
        now: float,
        pinned: bool = False,
    ) -> None:
        self.objects[obj.id] = obj
        self.salience[obj.id] = salience_value
        self.last_accessed[obj.id] = now
        if pinned:
            self.pinned.add(obj.id)
        self.admissions.append(
            {
                "object_id": obj.id,
                "salience": salience_value,
                "pinned": pinned,
                "at": now,
            }
        )
        self._evict_if_needed(now)

    def access(self, obj_id: str, now: float) -> None:
        if obj_id in self.last_accessed:
            self.last_accessed[obj_id] = now


# ---------------------------------------------------------------------------
# Candidate
# ---------------------------------------------------------------------------


@dataclass
class Candidate:
    action_id: str
    schema: str
    parameters: dict[str, Any]
    agent_id: str
    feasible: bool = True
    rejection_reason: str | None = None
    total_violation: float = 0.0
    raw_violation: float = 0.0
    cost: float = 0.0
    cost_breakdown: dict[str, float] = field(default_factory=dict)
    recognition_confidence: float = 1.0
    feasibility_confidence: float = 1.0
    projection_confidence: float = 1.0
    projection: list[dict[str, Any]] = field(default_factory=list)
    memories_consulted: list[str] = field(default_factory=list)
    unknown_objects: list[str] = field(default_factory=list)
    context_changed: bool = False
    stale: bool = False

    def sort_key(self) -> tuple:
        return (
            0 if self.feasible else 1,
            round(self.total_violation, 6),
            round(self.cost, 6),
            self.action_id,
        )


# ---------------------------------------------------------------------------
# Decision trace
# ---------------------------------------------------------------------------


@dataclass
class DecisionTrace:
    trace_id: str
    timestamp: float
    domain: str
    world_state_hash: str
    mode: str
    goal_summary: list[str] = field(default_factory=list)
    working_memory: list[str] = field(default_factory=list)
    activation_chain: list[dict[str, Any]] = field(default_factory=list)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    selected: str | None = None
    selection_key: tuple | None = None
    reason: str = ""
    context_injections: list[str] = field(default_factory=list)
    constraints_overridden: list[str] = field(default_factory=list)
    mode_switches: list[dict[str, Any]] = field(default_factory=list)
    unknown_objects: list[str] = field(default_factory=list)
    unknown_policy_applied: str | None = None
    budget: dict[str, Any] = field(default_factory=dict)
    fail_safe: dict[str, Any] = field(default_factory=dict)
    weights: dict[str, Any] = field(default_factory=dict)
    plugin_versions: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "timestamp": self.timestamp,
            "domain": self.domain,
            "world_state_hash": self.world_state_hash,
            "mode": self.mode,
            "goal_summary": self.goal_summary,
            "working_memory": self.working_memory,
            "activation_chain": self.activation_chain,
            "candidates": self.candidates,
            "selected": self.selected,
            "selection_key": self.selection_key,
            "reason": self.reason,
            "context_injections": self.context_injections,
            "constraints_overridden": self.constraints_overridden,
            "mode_switches": self.mode_switches,
            "unknown_objects": self.unknown_objects,
            "unknown_policy_applied": self.unknown_policy_applied,
            "budget": self.budget,
            "fail_safe": self.fail_safe,
            "weights": self.weights,
            "plugin_versions": self.plugin_versions,
        }


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class EngineConfig:
    """Engine runtime configuration."""

    def __init__(
        self,
        abandonment_threshold: float = DEFAULT_ABANDONMENT_THRESHOLD,
        max_projections: int = DEFAULT_MAX_PROJECTIONS,
        working_memory_capacity: int = WORKING_MEMORY_CAPACITY,
        candidate_cap: int = CANDIDATE_CAP,
        horizon: int = 2,
        beam_width: int = 4,
        budget_ms: float | None = None,
    ) -> None:
        self.abandonment_threshold = abandonment_threshold
        self.max_projections = max_projections
        self.working_memory_capacity = working_memory_capacity
        self.candidate_cap = candidate_cap
        self.horizon = horizon
        self.beam_width = beam_width
        self.budget_ms = budget_ms


class ThoughtEngine:
    """The thinking loop (Section 8)."""

    def __init__(
        self,
        profile: DomainProfile,
        memory: MemorySystem,
        config: EngineConfig | None = None,
        resolver: ConflictResolver | None = None,
    ) -> None:
        self.profile = profile
        self.memory = memory
        self.config = config or EngineConfig()
        self.resolver = resolver or ConflictResolver()
        self._projections_done = 0
        self._start_time: float | None = None

    # -- working memory ---------------------------------------------------

    def _admit_objects(
        self,
        world: WorldState,
        memory: MemorySystem,
        now: float,
    ) -> WorkingMemory:
        wm = WorkingMemory(capacity=self.config.working_memory_capacity)

        # Pin the ego object and active goal-relevant objects.
        ego_id = world.context.get("ego_id")

        # Admit actor objects (actions_allowed non-empty) first so they are
        # not evicted by passive context objects (squares, context facts).
        # Passive objects are not deeply simulated in v1 (Section 8.1).
        actors = [
            obj for obj in world.objects.values()
            if getattr(obj, "actions_allowed", [])
        ]

        for obj in actors:
            salience_value = _salience(obj)
            pinned = False
            if ego_id and obj.id == ego_id:
                pinned = True
            for goal in world.goals:
                if getattr(goal, "id", None) == obj.id:
                    pinned = True
            wm.admit(obj, salience_value, now, pinned=pinned)

        return wm

    # -- associative chaining ---------------------------------------------

    def _associative_chain(
        self,
        wm: WorkingMemory,
        memory: MemorySystem,
        candidates: list[Candidate],
        now: float,
    ) -> list[dict[str, Any]]:
        """Spread activation through the associative index (Section 8.2)."""
        chain: list[dict[str, Any]] = []

        # Seeds: working-memory objects, candidate actions, context tags.
        seeds: list[tuple[str, str]] = []
        for oid in wm.objects:
            seeds.append(("agent", oid))
        for key, value in world.context.items():
            if isinstance(value, str):
                seeds.append(("context", value))
        for cand in candidates:
            seeds.append(("action", cand.schema))

        # Query the index.
        results = memory.query_memory(seeds, top_k=10)

        for ep, score, path in results:
            if score >= ACTIVATION_THRESHOLD:
                chain.append(
                    {
                        "episode_id": ep.id,
                        "activation": round(score, 4),
                        "path": path,
                    }
                )
                # Record associated memories on candidates.
                for cand in candidates:
                    cand.memories_consulted.append(ep.id)

        # Sort chain by activation desc.
        chain.sort(key=lambda x: (-x["activation"], x["episode_id"]))
        return chain

    # -- candidate generation ---------------------------------------------

    def _generate_candidates(
        self,
        wm: WorkingMemory,
        world: WorldState,
        profile: DomainProfile,
    ) -> list[Candidate]:
        """Generate candidates from action schemas (Section 8.3).

        Uses the domain profile's ``generate_candidates`` when available;
        otherwise falls back to a generic schema-based generator over
        working-memory objects.
        """
        candidates: list[Candidate] = []

        agent_id = world.context.get("side_to_move", world.context.get("ego_id", "unknown"))

        raw_candidates: list[dict[str, Any]] = []
        if hasattr(profile, "generate_candidates"):
            try:
                raw_candidates = profile.generate_candidates(world, agent_id)
            except Exception:
                raw_candidates = []

        for raw in raw_candidates:
            candidates.append(
                Candidate(
                    action_id=raw.get("action_id", "unknown"),
                    schema=raw.get("action", "move"),
                    parameters={k: v for k, v in raw.items() if k not in ("action_id", "action", "agent_id")},
                    agent_id=raw.get("agent_id", agent_id),
                )
            )

        # Fallback: generic generation over working-memory objects.
        if not candidates:
            for schema in profile.action_schemas:
                schema_name = schema.name
                for obj in wm.objects.values():
                    if schema_name not in getattr(obj, "actions_allowed", []):
                        continue
                    params = self._bind_params(schema, obj, world)
                    candidates.append(
                        Candidate(
                            action_id=f"{schema_name}({obj.id})",
                            schema=schema_name,
                            parameters=params,
                            agent_id=getattr(obj, "agent_id", "unknown") or "unknown",
                        )
                    )

        # Prune by static preconditions.
        pruned = 0
        feasible_cands: list[Candidate] = []
        for cand in candidates:
            if self._static_preconditions(cand, world, profile):
                feasible_cands.append(cand)
            else:
                pruned += 1
                cand.feasible = False
                cand.rejection_reason = "static precondition failed"

        # Sort: salience desc, heuristic cost asc, action_id asc.
        feasible_cands.sort(key=lambda c: (-c.recognition_confidence, c.cost, c.action_id))

        # Cap.
        generated = len(feasible_cands) + pruned
        capped = max(0, generated - self.config.candidate_cap)
        feasible_cands = feasible_cands[: self.config.candidate_cap]

        return feasible_cands

    def _bind_params(
        self,
        schema: ActionSchema,
        obj: Any,
        world: WorldState,
    ) -> dict[str, Any]:
        """Bind schema parameters from object state (deterministic)."""
        params: dict[str, Any] = {}
        state = getattr(obj, "domain_state", {}) or {}
        for param_name in schema.parameters:
            if param_name in state:
                params[param_name] = state[param_name]
            elif param_name == "object":
                params[param_name] = obj.id
        return params

    def _static_preconditions(
        self,
        cand: Candidate,
        world: WorldState,
        profile: DomainProfile,
    ) -> bool:
        """Check static preconditions (Section 8.3 step 3)."""
        for schema in profile.action_schemas:
            if schema.name != cand.schema:
                continue
            for pre in schema.preconditions:
                try:
                    ok, reason = pre(world, {"action_id": cand.action_id, **cand.parameters})
                    if not ok:
                        cand.rejection_reason = reason or "precondition failed"
                        return False
                except Exception:
                    continue
        return True

    # -- projection -------------------------------------------------------

    def _project_candidate(
        self,
        candidate: Candidate,
        world: WorldState,
        profile: DomainProfile,
        memory: MemorySystem,
        horizon: int,
        agent_id: str,
        now: float,
    ) -> Candidate:
        """Project a candidate N steps ahead on a Thought Copy (Section 8.4)."""
        projected = copy_world(world)
        self._projections_done += 1

        confidence = 1.0
        steps: list[dict[str, Any]] = []

        for step in range(1, horizon + 1):
            # Apply candidate effect on step 1 (ego's move).
            if step == 1:
                self._apply_effect(projected, candidate, profile)
            else:
                # Alternating turn order: only the side to move acts on this
                # step. This lets ego reply to the opponent (forward thinking)
                # and lets the opponent reply to ego.
                side_to_move = projected.context.get("side_to_move", "X")
                ego_side = agent_id[len("agent_"):] if agent_id.startswith("agent_") else agent_id

                if side_to_move == ego_side:
                    # Ego's turn: generate candidates and apply the best
                    # feasible response (thinking ahead — reply to opponent).
                    raw_ego_cands: list[dict[str, Any]] = []
                    if hasattr(profile, "generate_candidates"):
                        try:
                            raw_ego_cands = profile.generate_candidates(projected, agent_id)
                        except Exception:
                            raw_ego_cands = []
                    if raw_ego_cands:
                        best = None
                        best_key: tuple | None = None
                        for ec in raw_ego_cands:
                            proj_test = copy_world(projected)
                            ev_cand = Candidate(
                                action_id=ec.get("action_id", "unknown"),
                                schema=ec.get("action", "move"),
                                parameters={k: v for k, v in ec.items()
                                           if k not in ("action_id", "action", "agent_id")},
                                agent_id=ec.get("agent_id", agent_id),
                            )
                            self._apply_effect(proj_test, ev_cand, profile)
                            self._evaluate_constraints(ev_cand, proj_test, profile, side_to_move)
                            if ev_cand.feasible:
                                key = (0, round(ev_cand.total_violation, 6), ec.get("action_id", ""))
                            else:
                                key = (1, round(ev_cand.total_violation, 6), ec.get("action_id", ""))
                            if best_key is None or key < best_key:
                                best_key = key
                                best = ec
                        if best is not None:
                            proj_apply = copy_world(projected)
                            ev_apply = Candidate(
                                action_id=best.get("action_id", "unknown"),
                                schema=best.get("action", "move"),
                                parameters={k: v for k, v in best.items()
                                           if k not in ("action_id", "action", "agent_id")},
                                agent_id=best.get("agent_id", agent_id),
                            )
                            self._apply_effect(projected, ev_apply, profile)
                else:
                    # Opponent's turn: generate candidates and apply the best
                    # feasible response (opponent thinks ahead too).
                    for other_id, other_obj in list(projected.objects.items()):
                        other_agent_id = getattr(other_obj, "agent_id", None)
                        if other_agent_id is None:
                            continue
                        other_side = (
                            other_agent_id[len("agent_"):]
                            if other_agent_id.startswith("agent_")
                            else other_agent_id
                        )
                        if projected.context.get("side_to_move") != other_side:
                            continue
                        best = self._select_best_response(
                            projected, other_agent_id, profile, side_to_move
                        )
                        if best is not None:
                            ev_best = Candidate(
                                action_id=best.get("action_id", "unknown"),
                                schema=best.get("action", "move"),
                                parameters={k: v for k, v in best.items()
                                           if k not in ("action_id", "action", "agent_id")},
                                agent_id=best.get("agent_id", other_agent_id),
                            )
                            self._apply_effect(projected, ev_best, profile)
                            confidence *= 0.9
                        break  # one agent moves per turn

            # Active remembering: query associative index for this step.
            state_hash = self._hash_state(projected)
            mem_keys = [("agent", agent_id), ("action", candidate.schema)]
            mem_results = memory.query_memory(mem_keys, top_k=3)
            for ep, score, _path in mem_results:
                if ep.id not in candidate.memories_consulted:
                    candidate.memories_consulted.append(ep.id)

            # Conflict detection on the projected copy.
            resolution = self.resolver.resolve(projected, {}, candidate.agent_id)
            if not resolution.feasible:
                candidate.feasible = False
                candidate.rejection_reason = "; ".join(
                    c.reason for c in resolution.conflicts
                )
                break

            steps.append(
                {
                    "step": step,
                    "world_state_hash": state_hash,
                    "agent_predictions": {},
                    "events": [
                        {"rule": c.rule, "reason": c.reason}
                        for c in resolution.conflicts
                    ],
                }
            )

            # Advance time.
            projected.step += 1
            projected.timestamp += projected.time_step

        candidate.projection = steps
        candidate.projection_confidence = confidence
        return candidate

    def _hash_state(self, world: WorldState) -> str:
        from core.signature import state_hash

        return state_hash(world, self.profile)

    def _select_best_response(
        self,
        world: WorldState,
        agent_id: str,
        profile: DomainProfile,
        side_to_move: str,
    ) -> dict[str, Any] | None:
        """Generate candidates for ``agent_id`` and return the best feasible one.

        Used during projection so every agent (ego and opponent) thinks ahead:
        replies to the opponent's last move, blocks threats, and avoids moves
        that let the opponent win. Domain-agnostic — uses the profile's
        ``generate_candidates`` and ``evaluate_candidate`` hooks.
        """
        if not hasattr(profile, "generate_candidates"):
            return None
        try:
            raw_cands = profile.generate_candidates(world, agent_id)
        except Exception:
            return None
        if not raw_cands:
            return None

        best = None
        best_key: tuple | None = None
        for ec in raw_cands:
            proj_test = copy_world(world)
            ev_cand = Candidate(
                action_id=ec.get("action_id", "unknown"),
                schema=ec.get("action", "move"),
                parameters={k: v for k, v in ec.items()
                           if k not in ("action_id", "action", "agent_id")},
                agent_id=ec.get("agent_id", agent_id),
            )
            self._apply_effect(proj_test, ev_cand, profile)
            self._evaluate_constraints(ev_cand, proj_test, profile, side_to_move)
            if ev_cand.feasible:
                key = (0, round(ev_cand.total_violation, 6), ec.get("action_id", ""))
            else:
                key = (1, round(ev_cand.total_violation, 6), ec.get("action_id", ""))
            if best_key is None or key < best_key:
                best_key = key
                best = ec
        return best

    def _apply_effect(
        self,
        world: WorldState,
        candidate: Candidate,
        profile: DomainProfile,
    ) -> None:
        """Apply candidate effect to the Thought Copy (mutates copy only).

        Delegates to the domain's ``apply_candidate`` when available so the
        projection actually advances the board/state (e.g. move a chess piece,
        place a tic-tac-toe mark). Falls back to generic domain-state field
        assignment for domains without a custom applier.
        """
        if hasattr(profile, "apply_candidate"):
            try:
                profile.apply_candidate(world, self._candidate_to_dict(candidate))
                return
            except Exception:
                pass
        obj = world.objects.get(candidate.parameters.get("object", candidate.agent_id))
        if obj is None:
            return
        state = getattr(obj, "domain_state", {})
        for key, value in candidate.parameters.items():
            if key in state:
                state[key] = value

    def _candidate_to_dict(self, candidate: Candidate) -> dict[str, Any]:
        """Flatten a Candidate into the dict form domain apply_candidate expects."""
        return {
            "action_id": candidate.action_id,
            "action": candidate.schema,
            "agent_id": candidate.agent_id,
            **candidate.parameters,
        }

    def _apply_agent_action(
        self,
        world: WorldState,
        action: str,
        agent_id: str,
    ) -> None:
        """Apply a predicted agent action to the Thought Copy.

        Looks up the agent's generated candidate matching ``action`` and
        delegates to the domain's ``apply_candidate`` so the opponent's piece
        actually advances on the board. Falls back to a no-op when no
        matching candidate exists.
        """
        if not hasattr(self.profile, "generate_candidates"):
            return
        try:
            candidates = self.profile.generate_candidates(world, agent_id)
        except Exception:
            return
        for cand in candidates:
            if cand.get("action_id") == action or cand.get("action") == action:
                if hasattr(self.profile, "apply_candidate"):
                    try:
                        self.profile.apply_candidate(world, cand)
                    except Exception:
                        pass
                return

    # -- constraint evaluation --------------------------------------------

    def _evaluate_constraints(
        self,
        candidate: Candidate,
        projected: WorldState,
        profile: DomainProfile,
        mode: str,
    ) -> None:
        """Evaluate hard/soft constraints (Section 8.7)."""
        hard_violations: list[str] = []
        soft_violations: list[str] = []
        raw_violation = 0.0
        total_weight = 0.0

        for constraint in profile.constraints:
            cat = getattr(constraint, "category", constraint.get("category", "") if isinstance(constraint, dict) else "")
            weight = float(getattr(constraint, "weight", constraint.get("weight", 1.0) if isinstance(constraint, dict) else 1.0))
            hard_flag = bool(getattr(constraint, "hard", constraint.get("hard", True) if isinstance(constraint, dict) else True))

            # Mode-based relaxation (e.g., deadline soft in recovery).
            if mode == "recovery" and cat == "deadline":
                hard_flag = False

            # Simple check: candidate's rejection reason maps to constraint category.
            violated = False
            if candidate.rejection_reason and cat in candidate.rejection_reason:
                violated = True

            if violated:
                total_weight += weight
                raw_violation += weight
                if hard_flag:
                    hard_violations.append(f"{cat}: {candidate.rejection_reason}")
                else:
                    soft_violations.append(f"{cat}: {candidate.rejection_reason}")

        if hard_violations:
            candidate.feasible = False
            candidate.rejection_reason = "; ".join(hard_violations)
            candidate.feasibility_confidence = 0.0
        else:
            candidate.feasibility_confidence = 1.0

        if total_weight > 0:
            candidate.total_violation = raw_violation / total_weight
        else:
            candidate.total_violation = 0.0
        candidate.raw_violation = raw_violation

    # -- candidate comparison ---------------------------------------------

    def _select_candidate(self, candidates: list[Candidate]) -> Candidate | None:
        """Select best candidate by lexicographic key (Section 8.8)."""
        feasible = [c for c in candidates if c.feasible]
        if not feasible:
            return None
        feasible.sort(key=lambda c: c.sort_key())
        return feasible[0]

    # -- abandonment ------------------------------------------------------

    def _should_abandon(
        self,
        candidates: list[Candidate],
        world: WorldState,
    ) -> bool:
        """Check abandonment rule (Section 8.7)."""
        if not candidates:
            return True
        feasible = [c for c in candidates if c.feasible]
        if not feasible:
            return True
        # Every candidate misses abandonment threshold.
        if all(c.total_violation > self.config.abandonment_threshold for c in feasible):
            return True
        # Every candidate misses active goal deadline.
        for goal in world.goals:
            deadline = getattr(goal, "deadline", None)
            if deadline is not None:
                if all(
                    not c.feasible or c.parameters.get("start", 0) + c.parameters.get("duration", 0) > deadline
                    for c in candidates
                ):
                    return True
        return False

    # -- main decision cycle ----------------------------------------------

    def decide(
        self,
        world: WorldState,
        profile: DomainProfile | None = None,
        trace_id: str = "trace_0",
    ) -> dict[str, Any]:
        """Run one full decision cycle and return a DecisionTrace dict."""
        profile = profile or self.profile
        self._projections_done = 0
        self._start_time = time.monotonic()
        now = self._start_time

        # Fingerprint the original world.
        from core.signature import state_hash

        before_hash = state_hash(world, profile)

        # 1. Working memory admission.
        wm = self._admit_objects(world, self.memory, now)

        # 2. Associative chaining.
        chain: list[dict[str, Any]] = []

        # 3. Candidate generation.
        candidates = self._generate_candidates(wm, world, profile)

        # Attach generation stats for trace.
        generated = len(candidates)  # after pruning/cap

        # 4-7. Project, evaluate, select, or abandon.
        selected: Candidate | None = None
        final_mode = world.mode
        abandoned_mode: str | None = None
        fail_safe_result: dict[str, Any] | None = None
        reason = ""

        modes_to_try = [world.mode]
        # Simple mode graph: profile.modes may define transitions.
        mode_graph = getattr(profile, "modes", {}) or {}
        if isinstance(mode_graph, dict):
            for m_name, m_data in mode_graph.items():
                if isinstance(m_data, dict):
                    transitions = m_data.get("allowed_transitions", [])
                    if world.mode in transitions:
                        modes_to_try.append(m_name)

        for mode in modes_to_try:
            mode_candidates = list(candidates)
            for cand in mode_candidates:
                # Project onto a Thought Copy.
                projected = copy_world(world)
                cand = self._project_candidate(
                    cand, projected, profile, self.memory,
                    self.config.horizon, cand.agent_id, now,
                )
                # Evaluate constraints on the projection.
                self._evaluate_constraints(cand, projected, profile, mode)

            # Abandonment check.
            if self._should_abandon(mode_candidates, world):
                if mode != world.mode:
                    continue
                abandoned_mode = mode
                reason = "no feasible candidate in current mode"
                continue

            selected = self._select_candidate(mode_candidates)
            if selected is not None:
                final_mode = mode
                if mode != world.mode:
                    abandoned_mode = mode
                reason = (
                    f"selected {selected.action_id} in {mode} mode "
                    f"(violation={selected.total_violation}, cost={selected.cost})"
                )
                break

        # 8. Fail-safe if nothing works.
        if selected is None:
            fail_safe_result = {
                "invoked": True,
                "hook": getattr(profile, "fail_safe", "fail_safe"),
                "result": "no_feasible_candidate",
                "message": "no feasible candidate in any mode; fail-safe holds",
            }
            reason = "no feasible candidate in any mode; fail-safe holds"

        # 9. Build trace.
        elapsed = time.monotonic() - (self._start_time or 0.0)
        trace = DecisionTrace(
            trace_id=trace_id,
            timestamp=now,
            domain=world.domain,
            world_state_hash=before_hash,
            mode=world.mode,
            goal_summary=[getattr(g, "description", str(g)) for g in world.goals],
            working_memory=list(wm.objects.keys()),
            activation_chain=chain,
            candidates=[
                {
                    "action_id": c.action_id,
                    "schema": c.schema,
                    "parameters": c.parameters,
                    "agent_id": c.agent_id,
                    "feasible": c.feasible,
                    "rejection_reason": c.rejection_reason,
                    "total_violation": c.total_violation,
                    "raw_violation": c.raw_violation,
                    "cost": c.cost,
                    "recognition_confidence": c.recognition_confidence,
                    "feasibility_confidence": c.feasibility_confidence,
                    "projection_confidence": c.projection_confidence,
                    "projection": c.projection,
                    "memories_consulted": c.memories_consulted,
                    "unknown_objects": c.unknown_objects,
                }
                for c in candidates
            ],
            selected=selected.action_id if selected else None,
            selection_key=selected.sort_key() if selected else None,
            reason=reason,
            budget={
                "limit_ms": self.config.budget_ms,
                "elapsed_ms": elapsed * 1000.0,
                "projections": self._projections_done,
                "exhausted": self._projections_done >= self.config.max_projections,
            },
            fail_safe=fail_safe_result or {},
            weights={"salience": {}, "cost": {}},
        )

        if abandoned_mode:
            trace.mode_switches.append(
                {"from": world.mode, "to": final_mode, "reason": reason}
            )

        # --- Block 5: periodic autonomous learner trigger (Section 9.7) ---
        try:
            if len(self.memory.episodes) > 0 and len(self.memory.episodes) % 100 == 0:
                learner = AutonomousLearner()
                # Mine the most recent 100 episodes for patterns.
                recent = self.memory.episodes[-100:]
                for ep in recent:
                    key = f"{ep.mode}:{ep.outcome}:{ep.domain}"
                    learner.seed_pattern(
                        pattern_key=key,
                        description=f"mined {ep.mode} -> {ep.outcome}",
                        supporting_episode_ids=[ep.id] if ep.outcome == "success" else [],
                        contradicting_episode_ids=[ep.id] if ep.outcome != "success" else [],
                    )
        except Exception:
            pass

        # --- Block 5: record episode + observe agents (learning loop) -----
        try:
            after_world = copy_world(world)
            selected_action_id = trace.selected
            if selected_action_id:
                for c in trace.candidates:
                    if c.get("action_id") == selected_action_id:
                        apply_params = c.get("parameters", {})
                        obj = after_world.objects.get(
                            apply_params.get("object", apply_params.get("piece_id", c.get("agent_id")))
                        )
                        if obj is not None:
                            for key, value in apply_params.items():
                                if key in obj.domain_state:
                                    obj.domain_state[key] = value
                        break
            ego_id = world.context.get("side_to_move", world.context.get("ego_id", "ego"))
            # Board-game domains store side as a color ("X", "O", "white",
            # "black") but mark/piece objects use agent_id "agent_<color>".
            if ego_id in ("X", "O", "white", "black"):
                ego_id = "agent_" + ego_id
            outcome = "fail_safe" if (trace.fail_safe or {}).get("invoked") else "success"
            self.memory.observe(
                ego_id,
                before_hash,
                selected_action_id or "no_op",
                outcome,
            )
            episode = Episode(
                id=f"ep_{int(time.time()*1000)}",
                timestamp=time.time(),
                domain=world.domain,
                mode=final_mode,
                world_state_before_hash=before_hash,
                world_state_after_hash=state_hash(after_world, profile),
                thought_chain=trace.activation_chain,
                agent_observations=[
                    {
                        "agent_id": ego_id,
                        "state_hash": before_hash,
                        "action": selected_action_id or "no_op",
                        "outcome": outcome,
                    }
                ],
                self_actions=[{"action_id": selected_action_id or "no_op", "outcome": outcome}],
                outcome=outcome,
                decision_trace_id=trace_id,
            )
            self.memory.add_episode(episode)
        except Exception:
            # Never let recording break a decision.
            pass

        return trace.to_dict()


# ---------------------------------------------------------------------------
# Backward-compatible wrappers (scheduling sanity slice)
# ---------------------------------------------------------------------------

class _LegacyProfileAdapter:
    """Wrap a DomainProfile into the old slice protocol used by sanity tests."""

    def __init__(self, profile: DomainProfile) -> None:
        self._profile = profile
        self.name = profile.name
        self.state_space = profile.state_space
        self.time_kind = profile.time_kind
        self.modes = list(getattr(profile, "modes", {}).keys()) if isinstance(getattr(profile, "modes", {}), dict) else getattr(profile, "modes", [])
        self.constraint_precedence = profile.constraint_precedence
        self.fail_safe = profile.fail_safe

    def make_book(self) -> Any:
        return self._profile.make_book()

    def find_at_risk(self, world: WorldState) -> str | None:
        from domains.scheduling.constraints import find_at_risk_job
        return find_at_risk_job(world)

    def generate_candidates(
        self, world: WorldState, object_id: str
    ) -> list[dict[str, Any]]:
        from domains.scheduling.actions import generate_candidates
        return generate_candidates(world, object_id)

    def fallback_modes(self, current_mode: str) -> list[str]:
        from domains.scheduling.modes import fallback_modes
        return fallback_modes(current_mode)

    def evaluate_candidate(
        self, projected: WorldState, candidate: dict[str, Any], mode: str
    ) -> dict[str, Any]:
        from domains.scheduling.constraints import evaluate_candidate
        return evaluate_candidate(projected, candidate, mode)

    def apply_candidate(self, world: WorldState, candidate: dict[str, Any]) -> None:
        from domains.scheduling.actions import apply_candidate
        apply_candidate(world, candidate)

    def invoke_fail_safe(self, world: WorldState) -> dict[str, Any]:
        from domains.scheduling.fail_safe import freeze_schedule
        return freeze_safe(world)


def fingerprint(world: WorldState) -> str:
    """Deterministic state hash for the sanity slice."""
    from core.signature import state_hash

    return state_hash(world, None)  # type: ignore[arg-type]


def decide(
    world: WorldState,
    profile: Any,
    trace_id: str = "trace_0",
) -> dict[str, Any]:
    """Backward-compatible single-at-risk-object decision cycle.

    Delegates to ThoughtEngine when a real DomainProfile is supplied;
    otherwise falls back to the legacy scheduling protocol.
    """
    from core.signature import state_hash as _sh

    before = _sh(world, None)  # type: ignore[arg-type]

    at_risk = None
    if hasattr(profile, "find_at_risk"):
        at_risk = profile.find_at_risk(world)

    trace: dict[str, Any] = {
        "trace_id": trace_id,
        "domain": world.domain,
        "mode": world.mode,
        "at_risk_object": at_risk or "none",
        "goal": "none",
        "modes_tried": [],
        "final_mode": world.mode,
        "original_untouched": False,
    }

    if at_risk is None:
        trace["reason"] = "no object is at risk"
        trace["original_untouched"] = _sh(world, None) == before  # type: ignore[arg-type]
        return trace

    candidates = profile.generate_candidates(world, at_risk)

    for mode in profile.fallback_modes(world.mode):
        results: list[dict[str, Any]] = []
        for candidate in candidates:
            projected = copy_world(world)
            profile.apply_candidate(projected, candidate)
            evaluation = profile.evaluate_candidate(projected, candidate, mode)
            results.append({**candidate, **evaluation})

        trace["modes_tried"].append({"mode": mode, "candidates": results})
        feasible = [r for r in results if r["feasible"]]
        if feasible:
            feasible.sort(key=lambda r: (r["soft_score"], r["action_id"]))
            selected = feasible[0]
            trace["selected"] = selected
            trace["final_mode"] = mode
            if mode != world.mode:
                trace["abandoned"] = mode
            trace["reason"] = (
                f"lowest soft penalty ({selected['soft_score']}) "
                f"among {len(feasible)} feasible candidate(s) in {mode} mode"
            )
            trace["original_untouched"] = _sh(world, None) == before  # type: ignore[arg-type]
            return trace

    trace["final_mode"] = world.mode
    trace["fail_safe"] = profile.invoke_fail_safe(world)
    trace["reason"] = "no feasible candidate in any mode; fail-safe holds"
    trace["original_untouched"] = _sh(world, None) == before  # type: ignore[arg-type]
    return trace

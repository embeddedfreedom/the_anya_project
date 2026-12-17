"""Block 4: Thought Engine (Sections 8.1-8.13, 19.5).

Full decision cycle:

  1. Admit objects to working memory by salience (capacity 7, pinned safe).
  2. Spread activation through the associative index (decay 0.5, 3 hops).
  3. Generate candidate actions (cap 64, static precondition pruning).
  4. Project each candidate ahead on a Thought Copy, predicting other
     agents through the profile's policy hooks and consulting memory at
     every projected step.
  5. Evaluate hard/soft constraints (profile predicates + domain hook),
     conflict events, and the unknown policy in each mode.
  6. Compare candidates by the lexicographic key: feasibility, violation,
     cost, action_id.
  7. If no feasible candidate works in the current mode, abandon to the
     next mode in the mode graph.
  8. If no mode works or the think-time budget expires without a feasible
     candidate, invoke the domain fail-safe hook.
  9. Emit a structured DecisionTrace and always store an Episode.

The core is domain-neutral: all domain semantics enter through the
``DomainProfile`` hooks and never via domain imports.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from dataclasses import dataclass, field, asdict
from typing import Any

from core.constraint import (
    aggregate_violations,
    constraint_applies,
    constraint_is_enabled,
    evaluate_constraint,
    precedence_order,
)
from core.copy import ConflictResolver, WorldState, copy_world
from core.errors import ProjectionError
from core.goal import GoalStack
from core.memory import (
    AssociativeIndex,
    Episode,
    MemorySystem,
    UnknownBucket,
)
from core.mode import reachable_modes
from core.policy import AgentModel, derive_intentions
from core.profile import ActionSchema, DomainProfile


WORKING_MEMORY_CAPACITY = 7
CANDIDATE_CAP = 64
ACTIVATION_DECAY = 0.5
MAX_HOPS = 3
ACTIVATION_THRESHOLD = 0.2
DEFAULT_ABANDONMENT_THRESHOLD = 0.8
DEFAULT_MAX_PROJECTIONS = 1000
DEFAULT_ITERATIVE_DEEPENING = False
DEFAULT_MAX_ITERATIONS = 3
DEFAULT_TRANSPO_TABLE_CAP = 10000
DEFAULT_PER_MODE_PROJECTION_BUDGET = 200
DEFAULT_FAIL_SAFE_CHAIN = True
DEFAULT_PROJECTION_VERIFY = True
DEFAULT_PRUNED_RESEED = True
DEFAULT_SAFE_DEFAULT_FALLBACK = False

DEFAULT_SALIENCE_WEIGHTS = {
    "proximity": 0.25,
    "relevance": 0.25,
    "novelty": 0.25,
    "threat": 0.25,
}
DEFAULT_COST_WEIGHTS = {
    "progress": 0.4,
    "time": 0.2,
    "distance": 0.2,
    "risk": 0.1,
    "energy": 0.1,
}


# ---------------------------------------------------------------------------
# Unknown policy (Section 8.11)
# ---------------------------------------------------------------------------


@dataclass
class UnknownPolicy:
    mode: str = "cautious"  # strict | cautious | permissive
    inflation_radius: float = 1.0
    max_unknown_fraction: float = 0.5
    on_critical_unknown: str = "fail_safe"  # fail_safe | ask_human | stop

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "inflation_radius": self.inflation_radius,
            "max_unknown_fraction": self.max_unknown_fraction,
            "on_critical_unknown": self.on_critical_unknown,
        }


# ---------------------------------------------------------------------------
# Working memory (Section 8.1)
# ---------------------------------------------------------------------------


def _salience(
    obj: Any,
    goal_progress: float | None = None,
    threat_level: float = 0.0,
    weights: dict[str, float] | None = None,
    influence_radius: float = 3.0,
) -> float:
    """Compute salience (Section 8.9): weighted [0,1] components."""
    w = dict(DEFAULT_SALIENCE_WEIGHTS)
    if weights:
        w.update(weights)

    proximity = 0.5
    state = getattr(obj, "domain_state", {}) or {}
    position = state.get("position")
    if isinstance(position, (list, tuple)) and position:
        try:
            dist = math.sqrt(sum(float(v) ** 2 for v in position))
            proximity = max(0.0, 1.0 - min(1.0, dist / max(influence_radius, 1e-9)))
        except (TypeError, ValueError):
            proximity = 0.0
    else:
        # Non-physical domains have no distance metric; neutral proximity.
        proximity = 0.5

    relevance = max(0.0, min(1.0, float(goal_progress or 0.0)))

    # Novelty: unknown/unrecognized objects are novel; known ones are not.
    novelty = 0.0
    class_name = getattr(obj, "class_name", "UNKNOWN")
    if not class_name or str(class_name).upper() == "UNKNOWN":
        novelty = 1.0
    elif getattr(obj, "state", "KNOWN") in ("UNKNOWN", "DISPUTED", "LOST"):
        novelty = 1.0

    threat = max(0.0, min(1.0, float(threat_level or 0.0)))
    s = (
        w.get("proximity", 0.25) * proximity
        + w.get("relevance", 0.25) * relevance
        + w.get("novelty", 0.25) * novelty
        + w.get("threat", 0.25) * threat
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
        self.promotions: list[dict[str, Any]] = []

    def _victim(self) -> str | None:
        evictable = [oid for oid in self.objects if oid not in self.pinned]
        if not evictable:
            return None
        lowest = min(self.salience.get(oid, 0.0) for oid in evictable)
        oldest = min(
            self.last_accessed.get(oid, 0.0)
            for oid in evictable
            if self.salience.get(oid, 0.0) == lowest
        )
        tied = [
            oid
            for oid in evictable
            if self.salience.get(oid, 0.0) == lowest
            and self.last_accessed.get(oid, 0.0) == oldest
        ]
        # Tie break explicitly: keep lexicographically smaller ids.
        return max(tied)

    def _evict_if_needed(self, now: float) -> None:
        while len(self.objects) > self.capacity:
            victim = self._victim()
            if victim is None:
                break
            self.objects.pop(victim, None)
            self.salience.pop(victim, None)
            self.last_accessed.pop(victim, None)
            self.pinned.discard(victim)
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
        if pinned:
            self.pinned.add(obj.id)
        self.objects[obj.id] = obj
        self.salience[obj.id] = float(salience_value)
        self.last_accessed[obj.id] = now
        self.admissions.append(
            {
                "object_id": obj.id,
                "salience": round(float(salience_value), 6),
                "pinned": bool(pinned),
                "at": now,
            }
        )
        self._evict_if_needed(now)

    def access(self, obj_id: str, now: float) -> None:
        if obj_id in self.last_accessed:
            self.last_accessed[obj_id] = now

    def promote(self, obj: Any, salience_value: float, now: float) -> None:
        if obj.id in self.objects:
            self.salience[obj.id] = max(
                self.salience.get(obj.id, 0.0), float(salience_value)
            )
            self.last_accessed[obj.id] = now
            self.promotions.append(
                {
                    "object_id": obj.id,
                    "salience": round(float(salience_value), 6),
                    "at": now,
                }
            )

    def details(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "objects": sorted(self.objects),
            "salience": {
                oid: round(self.salience.get(oid, 0.0), 6)
                for oid in sorted(self.objects)
            },
            "pinned": sorted(self.pinned),
            "admissions": list(self.admissions),
            "evictions": list(self.evictions),
            "promotions": list(self.promotions),
        }


# ---------------------------------------------------------------------------
# Candidate (Section 8.13)
# ---------------------------------------------------------------------------


@dataclass
class Candidate:
    action_id: str
    schema: str
    parameters: dict[str, Any]
    agent_id: str
    feasible: bool = True
    rejection_reason: str | None = None
    collision_events: list[dict[str, Any]] = field(default_factory=list)
    constraints: list[dict[str, Any]] = field(default_factory=list)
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
    revalidated: bool = False
    final_world: Any = field(default=None, repr=False, compare=False)

    def sort_key(self) -> tuple:
        return (
            0 if self.feasible else 1,
            round(float(self.total_violation), 6),
            round(float(self.cost), 6),
            self.action_id,
        )

    def to_trace(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "schema": self.schema,
            "parameters": copy.deepcopy(self.parameters),
            "agent_id": self.agent_id,
            "feasible": self.feasible,
            "rejection_reason": self.rejection_reason,
            "collision_events": copy.deepcopy(self.collision_events),
            "constraints": copy.deepcopy(self.constraints),
            "total_violation": round(float(self.total_violation), 6),
            "raw_violation": round(float(self.raw_violation), 6),
            "cost": round(float(self.cost), 6),
            "cost_breakdown": copy.deepcopy(self.cost_breakdown),
            "recognition_confidence": round(
                float(self.recognition_confidence), 6
            ),
            "feasibility_confidence": round(
                float(self.feasibility_confidence), 6
            ),
            "projection_confidence": round(
                float(self.projection_confidence), 6
            ),
            "projection": copy.deepcopy(self.projection),
            "memories_consulted": list(self.memories_consulted),
            "unknown_objects": list(self.unknown_objects),
            "context_changed": self.context_changed,
            "stale": self.stale,
            "revalidated": self.revalidated,
        }


# ---------------------------------------------------------------------------
# Decision trace (Section 8.13)
# ---------------------------------------------------------------------------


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
    # Extended traceable summaries (do not replace required fields).
    final_mode: str = ""
    working_memory_details: dict[str, Any] = field(default_factory=dict)
    candidate_generation: dict[str, Any] = field(default_factory=dict)
    mode_attempts: list[dict[str, Any]] = field(default_factory=list)
    context_injection_details: list[dict[str, Any]] = field(default_factory=list)
    intentions: list[dict[str, Any]] = field(default_factory=list)
    abandoned_modes: list[str] = field(default_factory=list)
    configuration_hash: str = ""
    budget_exhausted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "timestamp": self.timestamp,
            "domain": self.domain,
            "snapshot_id": self.snapshot_id,
            "world_state_hash": self.world_state_hash,
            "mode": self.mode,
            "final_mode": self.final_mode or self.mode,
            "goal_summary": self.goal_summary,
            "working_memory": self.working_memory,
            "working_memory_details": self.working_memory_details,
            "activation_chain": self.activation_chain,
            "candidates": self.candidates,
            "selected": self.selected,
            "selection_key": self.selection_key,
            "reason": self.reason,
            "context_injections": self.context_injections,
            "context_injection_details": self.context_injection_details,
            "constraints_overridden": self.constraints_overridden,
            "mode_switches": self.mode_switches,
            "abandoned_modes": self.abandoned_modes,
            "unknown_objects": self.unknown_objects,
            "unknown_policy_applied": self.unknown_policy_applied,
            "budget": self.budget,
            "budget_exhausted": self.budget_exhausted,
            "fail_safe": self.fail_safe,
            "weights": self.weights,
            "plugin_versions": self.plugin_versions,
            "configuration_hash": self.configuration_hash,
            "candidate_generation": self.candidate_generation,
            "mode_attempts": self.mode_attempts,
            "intentions": self.intentions,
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
        salience_weights: dict[str, float] | None = None,
        cost_weights: dict[str, float] | None = None,
        unknown_policy: Any = None,
        iterative_deepening: Any = None,
        max_iterations: Any = None,
        transpo_table_cap: Any = None,
        per_mode_projection_budget: Any = None,
        fail_safe_chain: Any = None,
        projection_verify: Any = None,
        pruned_reseed: Any = None,
        safe_default_fallback: Any = None,
    ) -> None:
        self.abandonment_threshold = abandonment_threshold
        self.max_projections = max_projections
        self.working_memory_capacity = working_memory_capacity
        self.candidate_cap = candidate_cap
        self.horizon = horizon
        self.beam_width = beam_width
        self.budget_ms = budget_ms
        self.salience_weights = dict(salience_weights or {})
        self.cost_weights = dict(cost_weights or {})
        self.unknown_policy = unknown_policy
        self.iterative_deepening = bool(iterative_deepening or DEFAULT_ITERATIVE_DEEPENING)
        self.max_iterations = int(max_iterations or DEFAULT_MAX_ITERATIONS)
        self.transpo_table_cap = int(transpo_table_cap or DEFAULT_TRANSPO_TABLE_CAP)
        self.per_mode_projection_budget = int(
            per_mode_projection_budget or DEFAULT_PER_MODE_PROJECTION_BUDGET
        )
        self.fail_safe_chain = bool(fail_safe_chain or DEFAULT_FAIL_SAFE_CHAIN)
        self.projection_verify = bool(projection_verify or DEFAULT_PROJECTION_VERIFY)
        self.pruned_reseed = bool(pruned_reseed or DEFAULT_PRUNED_RESEED)
        self.safe_default_fallback = bool(
            safe_default_fallback or DEFAULT_SAFE_DEFAULT_FALLBACK
        )

# ---------------------------------------------------------------------------
# Transposition table (deduplicates projected states across modes/iterations)
# ---------------------------------------------------------------------------

class _TranspoEntry:
    __slots__ = ("state_hash", "candidate_id", "feasible", "total_violation", "cost", "depth")

    def __init__(
        self,
        state_hash: str,
        candidate_id: str,
        feasible: bool,
        total_violation: float,
        cost: float,
        depth: int,
    ) -> None:
        self.state_hash = state_hash
        self.candidate_id = candidate_id
        self.feasible = feasible
        self.total_violation = total_violation
        self.cost = cost
        self.depth = depth

class TranspositionTable:
    """Bounded cache of projected state evaluations.

    Prevents recomputation when the same (world, candidate) pair is reached
    through different move orders or mode switches.
    """

    def __init__(self, cap: int = DEFAULT_TRANSPO_TABLE_CAP) -> None:
        self.cap = max(1, int(cap))
        self._table: dict[str, _TranspoEntry] = {}
        self._order: list[str] = []
        self.hits = 0
        self.misses = 0

    def _key(self, world_hash: str, candidate_id: str) -> str:
        return f"{world_hash}:{candidate_id}"

    def lookup(
        self, world_hash: str, candidate_id: str
    ) -> tuple[bool, float, float] | None:
        key = self._key(world_hash, candidate_id)
        entry = self._table.get(key)
        if entry is None:
            self.misses += 1
            return None
        self.hits += 1
        return entry.feasible, entry.total_violation, entry.cost

    def store(
        self,
        world_hash: str,
        candidate_id: str,
        feasible: bool,
        total_violation: float,
        cost: float,
        depth: int,
    ) -> None:
        key = self._key(world_hash, candidate_id)
        if key in self._table:
            self._table[key] = _TranspoEntry(
                world_hash, candidate_id, feasible, total_violation, cost, depth
            )
            return
        if len(self._table) >= self.cap:
            oldest = self._order.pop(0)
            self._table.pop(oldest, None)
        self._table[key] = _TranspoEntry(
            world_hash, candidate_id, feasible, total_violation, cost, depth
        )
        self._order.append(key)

    def clear(self) -> None:
        self._table.clear()
        self._order.clear()
        self.hits = 0
        self.misses = 0

    def stats(self) -> dict[str, Any]:
        return {
            "cap": self.cap,
            "size": len(self._table),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(
                self.hits / max(1, self.hits + self.misses), 6
            ),
        }

# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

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
        if resolver is None:
            for rule in getattr(profile, "conflict_rules", []) or []:
                if isinstance(rule, dict):
                    name = rule.get("name")
                    predicate = rule.get("predicate")
                else:
                    name = getattr(rule, "name", None)
                    predicate = getattr(rule, "predicate", None)
                if name and callable(predicate):
                    self.resolver.register_rule(name, predicate)
        self._projections_done = 0
        self._start_time: float | None = None
        self.transpo_table = TranspositionTable(cap=self.config.transpo_table_cap)

    # -- configuration helpers --------------------------------------------

    def _salience_weights(self, profile: DomainProfile) -> dict[str, float]:
        weights = dict(DEFAULT_SALIENCE_WEIGHTS)
        profile_weights = (profile.configuration or {}).get("salience_weights")
        if isinstance(profile_weights, dict):
            weights.update(
                {str(k): float(v) for k, v in profile_weights.items()}
            )
        for key, value in self.config.salience_weights.items():
            weights[str(key)] = float(value)
        return weights

    def _cost_weights(self, profile: DomainProfile) -> dict[str, float]:
        weights = dict(DEFAULT_COST_WEIGHTS)
        profile_weights = (profile.configuration or {}).get("cost_weights")
        if isinstance(profile_weights, dict):
            weights.update(
                {str(k): float(v) for k, v in profile_weights.items()}
            )
        for key, value in self.config.cost_weights.items():
            weights[str(key)] = float(value)
        return weights

    def _unknown_policy(self, profile: DomainProfile) -> UnknownPolicy:
        raw: Any = self.config.unknown_policy
        if raw is None:
            raw = (profile.configuration or {}).get("unknown_policy")
        if isinstance(raw, UnknownPolicy):
            return raw
        if isinstance(raw, dict):
            return UnknownPolicy(
                mode=str(raw.get("mode", "cautious")),
                inflation_radius=float(raw.get("inflation_radius", 1.0)),
                max_unknown_fraction=float(
                    raw.get("max_unknown_fraction", 0.5)
                ),
                on_critical_unknown=str(
                    raw.get("on_critical_unknown", "fail_safe")
                ),
            )
        if isinstance(raw, str) and raw:
            return UnknownPolicy(mode=raw)
        return UnknownPolicy()

    def _current_agent_id(
        self, world: WorldState, profile: DomainProfile
    ) -> str:
        context = world.context or {}
        agent_id = context.get("agent_id")
        if isinstance(agent_id, str) and agent_id:
            return agent_id
        hook = getattr(profile, "active_agent_ids", None)
        if callable(hook):
            try:
                active = list(hook(world) or [])
            except Exception:
                active = []
            if active:
                return str(active[0])
        ego_id = context.get("ego_id")
        if isinstance(ego_id, str) and ego_id:
            return ego_id
        return "ego"

    # -- working memory ---------------------------------------------------

    def _is_unknown(self, obj: Any) -> bool:
        state = getattr(obj, "state", "KNOWN")
        class_name = getattr(obj, "class_name", "")
        if state in ("UNKNOWN", "DISPUTED", "LOST"):
            return True
        if not class_name or str(class_name).upper() == "UNKNOWN":
            return True
        try:
            return float(getattr(obj, "recognition_confidence", 1.0)) < 0.5
        except (TypeError, ValueError):
            return True

    def _admit_objects(
        self,
        world: WorldState,
        memory: MemorySystem,
        now: float,
        weights: dict[str, float] | None = None,
    ) -> WorkingMemory:
        wm = WorkingMemory(capacity=self.config.working_memory_capacity)
        weights = weights or dict(DEFAULT_SALIENCE_WEIGHTS)
        context = world.context or {}

        pinned_ids: set[str] = set()
        ego_id = context.get("ego_id") or context.get("agent_id")
        if isinstance(ego_id, str) and ego_id:
            pinned_ids.add(ego_id)
        for goal in world.goals:
            for attr in ("id", "object_id", "target_id", "object"):
                value = getattr(goal, attr, None)
                if isinstance(value, str) and value in world.objects:
                    pinned_ids.add(value)
            goal_id = getattr(goal, "id", None)
            if goal_id in world.objects:
                pinned_ids.add(str(goal_id))

        scored: list[tuple[float, str, Any, bool]] = []
        for oid in sorted(world.objects):
            obj = world.objects[oid]
            state = getattr(obj, "domain_state", {}) or {}
            metadata = getattr(obj, "metadata", {}) or {}
            goal_progress = 0.0
            if oid in pinned_ids:
                goal_progress = 1.0
            elif getattr(obj, "agent_id", None) == "ego":
                goal_progress = 0.75
            threat = metadata.get(
                "threat_level", state.get("threat_level", 0.0)
            )
            salience_value = _salience(
                obj,
                goal_progress=goal_progress,
                threat_level=float(threat or 0.0),
                weights=weights,
            )
            pinned = (
                oid in pinned_ids
                or bool(metadata.get("critical", False))
                or bool(state.get("critical", False))
            )
            scored.append((salience_value, oid, obj, pinned))

        scored.sort(key=lambda item: (-item[0], item[1]))
        for salience_value, oid, obj, pinned in scored:
            wm.admit(obj, salience_value, now, pinned=pinned)
        return wm

    # -- associative chaining ---------------------------------------------

    def _associative_chain(
        self,
        world: WorldState,
        wm: WorkingMemory,
        candidates: list[Candidate],
        memory: MemorySystem,
        now: float,
        before_hash: str = "",
    ) -> list[dict[str, Any]]:
        """Spread activation through the associative index (Section 8.2)."""
        seeds: list[tuple[str, str]] = []
        for oid in sorted(wm.objects):
            obj = wm.objects[oid]
            class_name = getattr(obj, "class_name", "")
            if class_name and str(class_name).upper() != "UNKNOWN":
                seeds.append(("concept", str(class_name)))
            agent_id = getattr(obj, "agent_id", None)
            if agent_id:
                seeds.append(("agent", str(agent_id)))
        for cand in candidates:
            if cand.schema:
                seeds.append(("action", str(cand.schema)))
        context = world.context or {}
        tags = context.get("context_tags") or context.get("tags") or []
        if isinstance(tags, (list, tuple, set)):
            for tag in sorted(str(t) for t in tags):
                if tag:
                    seeds.append(("context", tag))
        if world.mode:
            seeds.append(("mode", str(world.mode)))
        if before_hash:
            seeds.append(("state_hash", before_hash))
        # Deduplicate while preserving deterministic order.
        seeds = list(dict.fromkeys(seeds))
        if not seeds:
            return []

        results = memory.query_memory(seeds, top_k=10)
        chain: list[dict[str, Any]] = []
        consulted: list[str] = []
        for ep, score, path in results:
            if score < ACTIVATION_THRESHOLD:
                continue
            if ep.id not in consulted:
                consulted.append(ep.id)
            if path:
                for link in path:
                    entry = dict(link)
                    entry["episode_id"] = ep.id
                    entry["activation"] = round(float(score), 6)
                    chain.append(entry)
            else:
                chain.append(
                    {
                        "from": "seed",
                        "to": ep.id,
                        "hop": 0,
                        "score": round(float(score), 6),
                        "link_type": "episode",
                        "episode_id": ep.id,
                        "activation": round(float(score), 6),
                    }
                )
        for cand in candidates:
            for ep_id in consulted:
                if ep_id not in cand.memories_consulted:
                    cand.memories_consulted.append(ep_id)
        chain.sort(
            key=lambda item: (
                item.get("hop", 0),
                -float(item.get("score", 0.0)),
                str(item.get("from", "")),
                str(item.get("to", "")),
                str(item.get("episode_id", "")),
            )
        )
        return chain

    # -- candidate generation ---------------------------------------------

    def _generate_candidates(
        self,
        wm: WorkingMemory,
        world: WorldState,
        profile: DomainProfile,
        agent_id: str,
    ) -> tuple[list[Candidate], list[Candidate], dict[str, Any]]:
        """Generate candidates (Section 8.3), returning retained/pruned/stats."""
        candidates: list[Candidate] = []
        generation_error: str | None = None
        generated_count = 0

        generator = getattr(profile, "generate_candidates", None)
        if callable(generator):
            try:
                raw_candidates = generator(world, agent_id)
            except Exception as exc:
                raw_candidates = []
                generation_error = f"{type(exc).__name__}: {exc}"
            if raw_candidates is None:
                raw_candidates = []
            if not isinstance(raw_candidates, (list, tuple)):
                generation_error = (
                    "generate_candidates returned "
                    f"{type(raw_candidates).__name__}, expected list"
                )
                raw_candidates = []
            for raw in raw_candidates:
                if not isinstance(raw, dict):
                    continue
                generated_count += 1
                schema = str(
                    raw.get("action")
                    or raw.get("schema")
                    or raw.get("primitive")
                    or "action"
                )
                parameters = {
                    key: copy.deepcopy(value)
                    for key, value in raw.items()
                    if key
                    not in ("action_id", "action", "schema", "agent_id")
                }
                action_id = raw.get("action_id")
                if not action_id:
                    action_id = f"{schema}({sorted(parameters.items())})"
                candidates.append(
                    Candidate(
                        action_id=str(action_id),
                        schema=schema,
                        parameters=parameters,
                        agent_id=str(raw.get("agent_id", agent_id)),
                        recognition_confidence=float(
                            raw.get("recognition_confidence", 1.0)
                        ),
                    )
                )
        else:
            # Generic schema-based fallback over working-memory objects.
            for schema in profile.action_schemas:
                for oid in sorted(wm.objects):
                    obj = wm.objects[oid]
                    if schema.name not in getattr(obj, "actions_allowed", []):
                        continue
                    params = self._bind_params(schema, obj, world)
                    generated_count += 1
                    action_id = f"{schema.name}({obj.id})"
                    candidates.append(
                        Candidate(
                            action_id=action_id,
                            schema=schema.name,
                            parameters=params,
                            agent_id=str(
                                getattr(obj, "agent_id", None) or agent_id
                            ),
                        )
                    )

        # Static precondition pruning.
        retained: list[Candidate] = []
        pruned: list[Candidate] = []
        for cand in candidates:
            ok, reason = self._static_preconditions(cand, world, profile)
            if ok:
                retained.append(cand)
            else:
                cand.feasible = False
                cand.rejection_reason = reason or "static precondition failed"
                cand.feasibility_confidence = 0.0
                pruned.append(cand)

        # Order by recognition confidence desc, then action_id asc.
        retained.sort(key=lambda c: (-c.recognition_confidence, c.action_id))
        cap = max(0, int(self.config.candidate_cap))
        capped_count = max(0, len(retained) - cap)
        retained = retained[:cap]

        stats = {
            "generated": generated_count,
            "pruned": len(pruned),
            "capped": capped_count,
            "retained": len(retained),
        }
        if generation_error:
            stats["error"] = generation_error
        return retained, pruned, stats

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
            elif param_name in ("object", "object_id", "target"):
                params[param_name] = obj.id
        return params

    def _static_preconditions(
        self,
        cand: Candidate,
        world: WorldState,
        profile: DomainProfile,
    ) -> tuple[bool, str | None]:
        """Check static preconditions (Section 8.3 step 3)."""
        action = self._candidate_to_dict(cand)
        for schema in profile.action_schemas:
            if schema.name != cand.schema:
                continue
            for pre in schema.preconditions:
                try:
                    result = pre(world, action)
                    if isinstance(result, tuple):
                        ok = bool(result[0]) if result else False
                        reason = str(result[1]) if len(result) > 1 else ""
                    else:
                        ok = bool(result)
                        reason = ""
                except Exception as exc:
                    return (
                        False,
                        f"precondition error: {type(exc).__name__}: {exc}",
                    )
                if not ok:
                    return False, reason or "precondition failed"
        return True, None

    # -- projection -------------------------------------------------------

    def _candidate_to_dict(self, candidate: Candidate) -> dict[str, Any]:
        """Rebuild the domain-facing action dict from a Candidate record."""
        data: dict[str, Any] = {
            "action_id": candidate.action_id,
            "action": candidate.schema,
            "agent_id": candidate.agent_id,
        }
        data.update(copy.deepcopy(candidate.parameters))
        return data

    def _apply_action_dict(
        self,
        world: WorldState,
        action: dict[str, Any],
        profile: DomainProfile,
    ) -> bool:
        """Apply one domain action dict to a world (normally a Thought Copy)."""
        apply_fn = getattr(profile, "apply_candidate", None)
        if callable(apply_fn):
            result = apply_fn(world, action)
            if result is False:
                return False
            return True

        target = None
        for value in action.values():
            if isinstance(value, str) and value in world.objects:
                target = world.objects[value]
                break
        if target is None:
            return False
        state = getattr(target, "domain_state", {}) or {}
        changed = False
        for key, value in action.items():
            if key in state:
                state[key] = value
                changed = True
        return changed

    def _is_terminal(self, world: WorldState, profile: DomainProfile) -> bool:
        hook = getattr(profile, "is_terminal", None)
        if callable(hook):
            try:
                return bool(hook(world))
            except Exception:
                return False
        return False

    def _next_agent_ids(
        self,
        world: WorldState,
        profile: DomainProfile,
        current_agent_id: str,
    ) -> list[str]:
        """Return the agent ids that act next, excluding the ego actor."""
        hook = getattr(profile, "active_agent_ids", None)
        if not callable(hook):
            return []
        try:
            active = list(hook(world) or [])
        except Exception:
            return []
        result: list[str] = []
        for agent_id in active:
            text = str(agent_id)
            if text != current_agent_id and text not in result:
                result.append(text)
        return result

    def _unknown_agent_ids(
        self, world: WorldState, agent_id: str
    ) -> bool:
        objects = [
            obj for obj in world.objects.values()
            if getattr(obj, "agent_id", None) == agent_id
        ]
        return bool(objects) and all(self._is_unknown(obj) for obj in objects)

    def _project_candidate(
        self,
        candidate: Candidate,
        world: WorldState,
        profile: DomainProfile,
        memory: MemorySystem,
        horizon: int,
        agent_id: str,
        now: float,
    ) -> tuple[Candidate, WorldState]:
        """Project a candidate on a Thought Copy (Section 8.4)."""
        world_hash = self._hash_state(world)
        projected = copy_world(world)
        self._projections_done += 1
        confidence = max(
            0.0, min(1.0, float(candidate.recognition_confidence))
        )
        steps: list[dict[str, Any]] = []

        def record_projection_error(step: int, exc: Exception) -> None:
            candidate.feasible = False
            candidate.feasibility_confidence = 0.0
            candidate.projection_confidence = 0.0
            candidate.rejection_reason = (
                f"projection error at step {step}: "
                f"{type(exc).__name__}: {exc}"
            )
            steps.append(
                {
                    "step": step,
                    "world_state_hash": self._hash_state(projected),
                    "agent_predictions": {},
                    "events": [
                        {
                            "type": "projection_error",
                            "step": step,
                            "exception_type": type(exc).__name__,
                            "message": str(exc),
                        }
                    ],
                    "memories": [],
                }
            )
            candidate.projection = steps
        # Transposition store: cache the evaluated result for reuse.
        self.transpo_table.store(
            world_hash, candidate.action_id,
            candidate.feasible,
            candidate.total_violation,
            candidate.cost,
            horizon,
        )


        # Step 1: apply the ego candidate action.
        try:
            applied = self._apply_action_dict(
                projected, self._candidate_to_dict(candidate), profile
            )
            if not applied:
                raise ProjectionError(
                    "apply_candidate reported failure",
                    step=1,
                    exception_type="ProjectionError",
                    action_id=candidate.action_id,
                )
        except Exception as exc:
            record_projection_error(1, exc)
            return candidate, projected

        state_hash = self._hash_state(projected)
        mem_keys = [
            ("state_hash", state_hash),
            ("agent", agent_id),
            ("action", candidate.schema),
        ]
        step_memories: list[str] = []
        for ep, _score, _path in memory.query_memory(mem_keys, top_k=3):
            if ep.id not in step_memories:
                step_memories.append(ep.id)
            if ep.id not in candidate.memories_consulted:
                candidate.memories_consulted.append(ep.id)
        steps.append(
            {
                "step": 1,
                "world_state_hash": state_hash,
                "agent_predictions": {
                    agent_id: {
                        "action_id": candidate.action_id,
                        "schema": candidate.schema,
                        "confidence": 1.0,
                        "basis": "self",
                    }
                },
                "events": [],
                "memories": step_memories,
            }
        )
        projected.step += 1
        projected.timestamp += projected.time_step

        # Steps 2..horizon: predict other agents through the domain policy.
        for step in range(2, horizon + 1):
            if self._is_terminal(projected, profile):
                break
            actor_ids = self._next_agent_ids(
                projected, profile, candidate.agent_id
            )
            if not actor_ids:
                break

            step_predictions: dict[str, Any] = {}
            for opponent_id in actor_ids:
                prediction: dict[str, Any] | None = None
                basis = "fallback"
                pred_conf = 0.3
                predictor = getattr(profile, "predict_agent_action", None)
                if callable(predictor):
                    try:
                        prediction = predictor(projected, opponent_id)
                    except Exception as exc:
                        prediction = None
                        if steps:
                            steps[-1].setdefault("events", []).append(
                                {
                                    "type": "prediction_error",
                                    "agent_id": opponent_id,
                                    "step": step,
                                    "exception_type": type(exc).__name__,
                                    "message": str(exc),
                                }
                            )
                if prediction is None:
                    gen = getattr(profile, "generate_candidates", None)
                    if callable(gen):
                        try:
                            generated_next = gen(projected, opponent_id)
                            if generated_next:
                                prediction = generated_next[0]
                        except Exception:
                            prediction = None
                if not isinstance(prediction, dict):
                    continue

                unknown_agent = self._unknown_agent_ids(
                    projected, opponent_id
                )
                if unknown_agent:
                    basis = "unknown_agent"
                    pred_conf = 0.3
                else:
                    basis = str(prediction.get("basis", "domain_policy"))
                    pred_conf = float(
                        prediction.get(
                            "confidence",
                            prediction.get("prediction_confidence", 0.9),
                        )
                    )
                pred_conf = max(0.0, min(1.0, pred_conf))
                try:
                    applied_pred = self._apply_action_dict(
                        projected, prediction, profile
                    )
                    if not applied_pred:
                        raise ProjectionError(
                            "predicted action could not be applied",
                            step=step,
                            exception_type="ProjectionError",
                            action_id=str(
                                prediction.get("action_id", "unknown")
                            ),
                        )
                except Exception as exc:
                    # A projected action failure rejects this candidate with
                    # the exact exception type and step (Section 9.9).
                    if not isinstance(exc, ProjectionError):
                        exc = ProjectionError(
                            f"{type(exc).__name__}: {exc}",
                            step=step,
                            exception_type=type(exc).__name__,
                            action_id=str(
                                prediction.get("action_id", "unknown")
                            ),
                        )
                    record_projection_error(step, exc)
                    return candidate, projected

                confidence = min(confidence, pred_conf)
                step_predictions[opponent_id] = {
                    "action_id": prediction.get(
                        "action_id", f"{prediction.get('action', 'action')}"
                    ),
                    "schema": prediction.get("action", "action"),
                    "confidence": round(pred_conf, 6),
                    "basis": basis,
                    "unknown_agent": unknown_agent,
                }

            if not step_predictions:
                break

            projected.step += 1
            projected.timestamp += projected.time_step
            state_hash = self._hash_state(projected)
            mem_keys = [
                ("state_hash", state_hash),
                ("action", candidate.schema),
            ]
            for opp_id in sorted(step_predictions):
                mem_keys.append(("agent", opp_id))
            step_memories = []
            for ep, _score, _path in memory.query_memory(mem_keys, top_k=3):
                if ep.id not in step_memories:
                    step_memories.append(ep.id)
                if ep.id not in candidate.memories_consulted:
                    candidate.memories_consulted.append(ep.id)
            steps.append(
                {
                    "step": step,
                    "world_state_hash": state_hash,
                    "agent_predictions": step_predictions,
                    "events": [],
                    "memories": step_memories,
                }
            )

        # Conflict detection on the projected copy (Section 7.4).
        candidate_dict = self._candidate_to_dict(candidate)
        try:
            resolution = self.resolver.resolve(
                projected, candidate_dict, candidate.agent_id
            )
        except Exception as exc:
            resolution = None
            steps.append(
                {
                    "step": len(steps) + 1,
                    "world_state_hash": self._hash_state(projected),
                    "agent_predictions": {},
                    "events": [
                        {
                            "type": "conflict_resolver_error",
                            "exception_type": type(exc).__name__,
                            "message": str(exc),
                        }
                    ],
                    "memories": [],
                }
            )
        if resolution is not None:
            for conflict in resolution.conflicts:
                event = {
                    "rule": conflict.rule,
                    "reason": conflict.reason,
                    "severity": conflict.severity,
                    "objects": list(conflict.objects),
                    "values": copy.deepcopy(conflict.values),
                }
                candidate.collision_events.append(event)
                if steps:
                    steps[-1].setdefault("events", []).append(event)

        candidate.projection = steps
        candidate.projection_confidence = max(0.0, min(1.0, confidence))
        candidate.final_world = projected
        return candidate, projected

    def _hash_state(self, world: WorldState) -> str:
        from core.signature import state_hash

        return state_hash(world, self.profile)

    # -- constraint / unknown evaluation ----------------------------------

    def _apply_unknown_policy(
        self,
        candidate: Candidate,
        projected: WorldState,
        profile: DomainProfile,
        policy: UnknownPolicy,
    ) -> None:
        unknown_ids = sorted(
            oid
            for oid, obj in projected.objects.items()
            if self._is_unknown(obj)
        )
        candidate.unknown_objects = unknown_ids
        if not unknown_ids:
            return
        if policy.mode == "strict":
            candidate.feasible = False
            candidate.feasibility_confidence = 0.0
            message = (
                "unknown object(s) "
                + ", ".join(unknown_ids)
                + " rejected under strict unknown policy"
            )
            candidate.rejection_reason = (
                f"{candidate.rejection_reason}; {message}"
                if candidate.rejection_reason
                else message
            )
            return
        if policy.mode == "permissive":
            return

        # cautious (default)
        fraction = len(unknown_ids) / max(1, len(projected.objects))
        candidate.projection_confidence = max(
            0.0, candidate.projection_confidence * (1.0 - fraction)
        )
        if fraction > policy.max_unknown_fraction:
            candidate.feasible = False
            candidate.feasibility_confidence = 0.0
            message = (
                f"critical unknown fraction {fraction:.3f} > "
                f"{policy.max_unknown_fraction:.3f} "
                f"(policy={policy.on_critical_unknown}, unknown={','.join(unknown_ids)})"
            )
            candidate.rejection_reason = (
                f"{candidate.rejection_reason}; {message}"
                if candidate.rejection_reason
                else message
            )

    def _domain_constraint_records(
        self,
        evaluation: dict[str, Any],
        profile: DomainProfile,
        mode: str,
    ) -> list[dict[str, Any]]:
        if isinstance(evaluation.get("constraints"), list):
            records: list[dict[str, Any]] = []
            for item in evaluation["constraints"]:
                if isinstance(item, dict):
                    record = dict(item)
                    record.setdefault("hard", bool(record.get("hard", True)))
                    record.setdefault("weight", 1.0)
                    record.setdefault(
                        "contribution",
                        float(record.get("weight", 1.0))
                        * float(record.get("violation", 0.0)),
                    )
                    records.append(record)
            return records

        by_category: dict[str, Any] = {}
        for constraint in profile.constraints:
            category = (
                constraint.get("category")
                if isinstance(constraint, dict)
                else getattr(constraint, "category", "")
            )
            by_category[str(category)] = constraint

        records = []
        for kind, messages, hard_default in (
            ("hard", evaluation.get("hard_violations") or [], True),
            ("soft", evaluation.get("soft_violations") or [], False),
        ):
            for message in messages:
                text = str(message)
                category = text.split(":", 1)[0].strip()
                constraint = by_category.get(category)
                cid = (
                    constraint.get("id", category)
                    if isinstance(constraint, dict)
                    else getattr(constraint, "id", category)
                )
                weight = float(
                    constraint.get("weight", 1.0)
                    if isinstance(constraint, dict)
                    else getattr(constraint, "weight", 1.0)
                )
                if kind == "hard":
                    hard = True
                else:
                    hard_hook = getattr(profile, "constraint_is_hard", None)
                    if callable(hard_hook) and constraint is not None:
                        try:
                            hard = bool(hard_hook(constraint, mode))
                        except Exception:
                            hard = bool(hard_default)
                    else:
                        hard = False
                records.append(
                    {
                        "id": str(cid),
                        "category": category or kind,
                        "hard": hard,
                        "weight": weight,
                        "violation": 1.0,
                        "contribution": weight,
                        "detail": text,
                        "source": "domain_evaluation",
                    }
                )
        return records

    def _default_cost(
        self,
        candidate: Candidate,
        evaluation: dict[str, Any],
        profile: DomainProfile,
        cost_weights: dict[str, float],
    ) -> tuple[float, dict[str, float]]:
        progress = float(evaluation.get("goal_progress", 0.0) or 0.0)
        progress = max(0.0, min(1.0, progress))
        parameters = candidate.parameters
        duration = float(
            evaluation.get(
                "duration", parameters.get("duration", 0.0) or 0.0
            )
            or 0.0
        )
        horizon = max(1, int(self.config.horizon))
        time_component = max(0.0, min(1.0, duration / horizon))
        distance = float(evaluation.get("distance", 0.0) or 0.0)
        max_distance = float(
            evaluation.get("max_distance", 1.0) or 1.0
        )
        distance_component = max(
            0.0, min(1.0, distance / max(max_distance, 1e-9))
        )
        risk = max(
            0.0, min(1.0, float(evaluation.get("risk", 0.0) or 0.0))
        )
        energy = max(
            0.0, min(1.0, float(evaluation.get("energy", 0.0) or 0.0))
        )
        breakdown = {
            "progress": cost_weights.get("progress", 0.4)
            * (1.0 - progress),
            "time": cost_weights.get("time", 0.2) * time_component,
            "distance": cost_weights.get("distance", 0.2)
            * distance_component,
            "risk": cost_weights.get("risk", 0.1) * risk,
            "energy": cost_weights.get("energy", 0.1) * energy,
        }
        cost = max(0.0, min(1.0, sum(breakdown.values())))
        return cost, {
            key: round(float(value), 6) for key, value in breakdown.items()
        }

    def _evaluate_candidate(
        self,
        candidate: Candidate,
        projected: WorldState,
        profile: DomainProfile,
        mode: str,
        policy: UnknownPolicy,
        cost_weights: dict[str, float],
    ) -> None:
        # Preserve projection failures; evaluate everything else fresh.
        projection_failed = (
            not candidate.feasible
            and candidate.rejection_reason is not None
            and "projection error" in candidate.rejection_reason
        )
        if not projection_failed:
            candidate.feasible = True
            candidate.rejection_reason = None
        candidate.constraints = []
        candidate.total_violation = 0.0
        candidate.raw_violation = 0.0
        candidate.cost = 0.0
        candidate.cost_breakdown = {}
        candidate.feasibility_confidence = 1.0 if candidate.feasible else 0.0

        if not projection_failed:
            # 1. Hard/soft conflict events via the domain conflict hook.
            conflict_hook = getattr(profile, "conflict_is_hard", None)
            for event in candidate.collision_events:
                if callable(conflict_hook):
                    try:
                        hard = bool(conflict_hook(event, mode))
                    except Exception:
                        hard = event.get("severity") == "hard"
                else:
                    hard = event.get("severity") == "hard"
                if hard:
                    candidate.feasible = False
                    candidate.feasibility_confidence = 0.0
                    message = (
                        f"conflict {event.get('rule')}: "
                        f"{event.get('reason')}"
                    )
                    candidate.rejection_reason = (
                        f"{candidate.rejection_reason}; {message}"
                        if candidate.rejection_reason
                        else message
                    )

            # 2. Unknown policy.
            self._apply_unknown_policy(
                candidate, projected, profile, policy
            )

            # 3. Profile constraints with callable predicates.
            records: list[dict[str, Any]] = []
            ordered = precedence_order(
                list(profile.constraints),
                list(getattr(profile, "constraint_precedence", []) or []),
            )
            candidate_dict = self._candidate_to_dict(candidate)
            for constraint in ordered:
                if not constraint_is_enabled(constraint):
                    continue
                if not constraint_applies(constraint, candidate_dict, mode):
                    continue
                predicate = (
                    constraint.get("predicate")
                    if isinstance(constraint, dict)
                    else getattr(constraint, "predicate", None)
                )
                if not callable(predicate):
                    continue
                record = evaluate_constraint(
                    constraint, projected, candidate_dict, mode, profile
                )
                record["category"] = (
                    constraint.get("category", "")
                    if isinstance(constraint, dict)
                    else getattr(constraint, "category", "")
                )
                records.append(record)
                if (
                    record.get("hard")
                    and float(record.get("violation", 0.0)) > 0.0
                ):
                    candidate.feasible = False
                    candidate.feasibility_confidence = 0.0
                    message = (
                        f"{record.get('category') or record.get('id')}: "
                        f"{record.get('detail') or 'violated'}"
                    )
                    candidate.rejection_reason = (
                        f"{candidate.rejection_reason}; {message}"
                        if candidate.rejection_reason
                        else message
                    )

            # 4. Domain-level constraint/cost evaluation hook.
            eval_fn = getattr(profile, "evaluate_candidate", None)
            evaluation: dict[str, Any] = {}
            if callable(eval_fn):
                try:
                    raw_eval = eval_fn(projected, candidate_dict, mode)
                    if isinstance(raw_eval, dict):
                        evaluation = raw_eval
                    else:
                        candidate.feasible = False
                        candidate.feasibility_confidence = 0.0
                        message = (
                            "evaluate_candidate returned "
                            f"{type(raw_eval).__name__}, expected dict"
                        )
                        candidate.rejection_reason = (
                            f"{candidate.rejection_reason}; {message}"
                            if candidate.rejection_reason
                            else message
                        )
                except Exception as exc:
                    candidate.feasible = False
                    candidate.feasibility_confidence = 0.0
                    message = (
                        "constraint evaluation error: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    candidate.rejection_reason = (
                        f"{candidate.rejection_reason}; {message}"
                        if candidate.rejection_reason
                        else message
                    )
                    records.append(
                        {
                            "id": "evaluation_error",
                            "category": "error",
                            "hard": True,
                            "weight": 1.0,
                            "violation": 1.0,
                            "contribution": 1.0,
                            "detail": message,
                            "source": "engine",
                        }
                    )

            domain_records = self._domain_constraint_records(
                evaluation, profile, mode
            )
            records.extend(domain_records)
            candidate.constraints = records

            if evaluation:
                evaluation_feasible = evaluation.get("feasible", True)
                hard_messages = evaluation.get("hard_violations") or []
                if evaluation_feasible is False or hard_messages:
                    candidate.feasible = False
                    candidate.feasibility_confidence = 0.0
                    if hard_messages:
                        message = "; ".join(
                            str(item) for item in hard_messages
                        )
                        if (
                            not candidate.rejection_reason
                            or message not in candidate.rejection_reason
                        ):
                            candidate.rejection_reason = (
                                f"{candidate.rejection_reason}; {message}"
                                if candidate.rejection_reason
                                else message
                            )

                if "feasibility_confidence" in evaluation:
                    try:
                        value = float(
                            evaluation["feasibility_confidence"]
                        )
                        candidate.feasibility_confidence = max(
                            0.0, min(1.0, value)
                        )
                    except (TypeError, ValueError):
                        candidate.feasibility_confidence = (
                            1.0 if candidate.feasible else 0.0
                        )

                if "cost" in evaluation and evaluation["cost"] is not None:
                    try:
                        candidate.cost = max(
                            0.0, min(1.0, float(evaluation["cost"]))
                        )
                    except (TypeError, ValueError):
                        candidate.cost = 0.0
                else:
                    candidate.cost, breakdown = self._default_cost(
                        candidate, evaluation, profile, cost_weights
                    )
                    if "cost_breakdown" not in evaluation:
                        candidate.cost_breakdown = breakdown

                if isinstance(evaluation.get("cost_breakdown"), dict):
                    candidate.cost_breakdown = {
                        str(k): float(v)
                        for k, v in evaluation["cost_breakdown"].items()
                    }
                elif not candidate.cost_breakdown:
                    candidate.cost_breakdown = {
                        "domain_cost": round(candidate.cost, 6)
                    }

                if "total_violation" in evaluation and evaluation[
                    "total_violation"
                ] is not None:
                    try:
                        candidate.total_violation = max(
                            0.0,
                            min(
                                1.0,
                                float(evaluation["total_violation"]),
                            ),
                        )
                    except (TypeError, ValueError):
                        pass
                    if "raw_violation" in evaluation:
                        try:
                            candidate.raw_violation = float(
                                evaluation["raw_violation"]
                            )
                        except (TypeError, ValueError):
                            pass
                    else:
                        candidate.raw_violation = candidate.total_violation
                else:
                    aggregate = aggregate_violations(records)
                    candidate.raw_violation = aggregate["raw_violation"]
                    candidate.total_violation = aggregate["total_violation"]
                    if "raw_violation" in evaluation:
                        try:
                            candidate.raw_violation = float(
                                evaluation["raw_violation"]
                            )
                        except (TypeError, ValueError):
                            pass
            else:
                aggregate = aggregate_violations(records)
                candidate.raw_violation = aggregate["raw_violation"]
                candidate.total_violation = aggregate["total_violation"]
                candidate.cost, candidate.cost_breakdown = (
                    self._default_cost(
                        candidate, {}, profile, cost_weights
                    )
                )

            if not candidate.feasible:
                candidate.feasibility_confidence = 0.0
                if not candidate.rejection_reason:
                    # Guarantee every rejection has a specific reason.
                    violated = [
                        str(record.get("id"))
                        for record in candidate.constraints
                        if float(record.get("violation", 0.0)) > 0.0
                    ]
                    candidate.rejection_reason = (
                        "rejected constraints: "
                        + (", ".join(violated) if violated else "infeasible")
                    )
        else:
            candidate.feasibility_confidence = 0.0

        candidate.revalidated = bool(candidate.context_changed)
        candidate.stale = False

    def _goal_satisfied(self, goal: Any, projected: Any) -> bool:
        predicate = getattr(goal, "predicate", None)
        if callable(predicate) and projected is not None:
            try:
                return bool(predicate(projected))
            except Exception:
                return False
        return True

    def _should_abandon(
        self,
        candidates: list[Candidate],
        profile: DomainProfile,
        threshold: float,
    ) -> tuple[bool, str]:
        feasible = [c for c in candidates if c.feasible]
        if not feasible:
            reasons = [
                c.rejection_reason
                for c in candidates
                if c.rejection_reason
            ]
            detail = reasons[0] if reasons else "no candidates generated"
            return True, f"no feasible candidate: {detail}"

        violating = [
            c.total_violation
            for c in feasible
            if c.total_violation > threshold
        ]
        if len(violating) == len(feasible):
            return (
                True,
                f"all candidates exceed abandonment threshold "
                f"{threshold}: {sorted(round(v, 6) for v in violating)}",
            )

        deadline_hook = getattr(profile, "goal_deadline_exceeded", None)
        for goal in getattr(self, "_current_goals", []) or []:
            if getattr(goal, "status", "active") != "active":
                continue
            deadline = getattr(goal, "deadline", None)
            if deadline is not None and callable(deadline_hook):
                if all(
                    deadline_hook(goal, self._candidate_to_dict(c))
                    for c in feasible
                ):
                    return (
                        True,
                        f"every feasible candidate misses goal "
                        f"{getattr(goal, 'id', '')!r} deadline {deadline}",
                    )
            predicate = getattr(goal, "predicate", None)
            if callable(predicate):
                if all(
                    not self._goal_satisfied(goal, c.final_world)
                    for c in feasible
                ):
                    return (
                        True,
                        f"every feasible candidate misses goal "
                        f"{getattr(goal, 'id', '')!r} success condition",
                    )
        return False, ""

    # -- Block 4 hardening: intent inference, social risk, safe-default -----

    def _infer_intentions(
        self,
        world: WorldState,
        agent_id: str,
        profile: DomainProfile,
        memory: MemorySystem,
    ) -> list[dict[str, Any]]:
        """Infer agent intentions from behavior patterns (Block 4 hardening).

        Domain-neutral: uses the profile's infer_intentions hook when
        available, otherwise derives intentions from object-level
        intentions fields and recent agent observations in memory.  Returns
        a list of {goal_hint, predicted_action, confidence, basis} dicts.
        """
        intentions: list[dict[str, Any]] = []

        # Domain hook first.
        hook = getattr(profile, "infer_intentions", None)
        if callable(hook):
            try:
                raw = hook(world, agent_id)
            except Exception:
                raw = []
            for item in raw or []:
                if isinstance(item, dict):
                    intentions.append(dict(item))
            if intentions:
                return intentions

        # Fallback: read intentions from object fields and agent models.
        objects = getattr(world, "objects", None) or {}
        for obj in objects.values():
            obj_agent = getattr(obj, "agent_id", None)
            if obj_agent is None or obj_agent == agent_id:
                continue
            obj_intentions = getattr(obj, "intentions", None) or []
            for item in obj_intentions:
                if isinstance(item, dict):
                    intentions.append(dict(item))

        # Enrich with memory-based agent model predictions.
        try:
            model = memory.get_agent_model(agent_id)
        except Exception:
            model = None
        if model is not None:
            # Find the most frequent recent action as a predicted goal hint.
            pattern_counts = getattr(model, "pattern_counts", None) or {}
            if pattern_counts:
                best_action = min(
                    pattern_counts, key=lambda a: (-pattern_counts[a], a)
                )
                intentions.append(
                    {
                        "goal_hint": f"predicted_{best_action}",
                        "predicted_action": best_action,
                        "confidence": 0.3,
                        "basis": "agent_model",
                    }
                )

        return intentions[:64]

    def _social_risk_weight(
        self,
        world: WorldState,
        agent_id: str,
        candidate: Candidate,
    ) -> float:
        """Social risk weight for a candidate (Block 4 hardening).

        Increases cost for candidates that move toward high-threat,
        low-predictability agents.  Returns an additive cost in [0, 1].
        Domain-neutral: uses object threat_level and predictability fields.
        """
        risk = 0.0
        to_sq = candidate.parameters.get("to_square") or candidate.parameters.get(
            "target"
        )
        to_obj_id = candidate.parameters.get("target_id") or candidate.parameters.get(
            "object_id"
        )

        objects = getattr(world, "objects", None) or {}
        for obj in objects.values():
            obj_agent = getattr(obj, "agent_id", None)
            if obj_agent is None or obj_agent == agent_id:
                continue
            threat = float(getattr(obj, "threat_level", 0.0) or 0.0)
            predict = float(getattr(obj, "predictability", 1.0) or 1.0)
            if threat <= 0.0:
                continue
            # Unpredictable + threatening = high social risk.
            agent_risk = threat * (1.0 - predict)
            # If the candidate targets this object or is near it, weight higher.
            target_match = (
                to_obj_id == obj.id
                or to_sq == getattr(obj, "domain_state", {}).get("square")
                or to_sq == getattr(obj, "space", {}).get("position")
            )
            if target_match:
                risk += agent_risk
            else:
                risk += agent_risk * 0.3  # nearby but not targeted

        return max(0.0, min(1.0, risk))

    def _safe_default_fallback(
        self,
        evaluated: list[Candidate],
        profile: DomainProfile,
        world: WorldState,
        agent_id: str,
    ) -> Candidate | None:
        """Safe-default fallback when no feasible candidate exists (Block 4).

        Instead of immediately invoking fail-safe, returns the candidate
        with the lowest total risk (threat + unpredictability) so the
        system takes the least harmful action rather than freezing.
        Returns None if no candidates exist.
        """
        if not evaluated:
            return None
        # Sort by total risk: lowest violation + lowest social risk first.
        def risk_key(c: Candidate) -> tuple:
            social = self._social_risk_weight(world, agent_id, c)
            return (
                float(c.total_violation or 0.0) + social,
                float(c.cost or 0.0),
                c.action_id,
            )

        return min(evaluated, key=risk_key)

    # -- fail-safe --------------------------------------------------------

    def _invoke_fail_safe(
        self,
        profile: DomainProfile,
        world: WorldState,
        trace_so_far: dict[str, Any],
        reason: str,
    ) -> dict[str, Any]:
        hook_name = str(getattr(profile, "fail_safe", "") or "fail_safe")
        hook = getattr(profile, "invoke_fail_safe", None)
        if not callable(hook) and hook_name:
            candidate_hook = getattr(profile, hook_name, None)
            if callable(candidate_hook):
                hook = candidate_hook
        if not callable(hook):
            return {
                "invoked": False,
                "hook": hook_name,
                "result": "no_hook",
                "message": f"no fail-safe hook configured; reason={reason}",
                "reason": reason,
            }
        try:
            try:
                raw = hook(world)
            except TypeError:
                raw = hook(world, trace_so_far, reason)
            if raw is None:
                return {
                    "invoked": True,
                    "hook": hook_name,
                    "result": "no_result",
                    "message": "fail-safe hook returned None; trace recorded",
                    "reason": reason,
                }
            if hasattr(raw, "__dataclass_fields__"):
                result = asdict(raw)
            elif isinstance(raw, dict):
                result = dict(raw)
            else:
                result = {"result": raw}
            result.setdefault("invoked", True)
            result.setdefault("hook", hook_name)
            result.setdefault("message", reason)
            result.setdefault("reason", reason)
            return result
        except Exception as exc:
            return {
                "invoked": True,
                "hook": hook_name,
                "result": "error",
                "message": (
                    f"fail-safe hook raised {type(exc).__name__}: {exc}"
                ),
                "reason": reason,
                "exception_type": type(exc).__name__,
            }

    # -- context facts ----------------------------------------------------

    def _apply_context_facts(
        self,
        world: WorldState,
        profile: DomainProfile,
        context_facts: Any,
    ) -> tuple[WorkingState, list[str], list[dict[str, Any]], set[str], set[str]]:
        thought_world = copy_world(world)
        state = WorkingState(world=thought_world)

        if context_facts is None:
            facts: list[Any] = []
        elif isinstance(context_facts, (list, tuple)):
            facts = list(context_facts)
        else:
            facts = [context_facts]

        for index, raw_fact in enumerate(facts):
            if isinstance(raw_fact, dict):
                fact = copy.deepcopy(raw_fact)
                fact_id = str(
                    fact.get("id")
                    or fact.get("fact_id")
                    or fact.get("name")
                    or f"context_{index + 1}"
                )
            else:
                fact = {"id": str(raw_fact)}
                fact_id = str(raw_fact)

            touched_ids: set[str] = set()
            touched_classes: set[str] = set()
            for key in (
                "object_ids",
                "objects",
                "affected_objects",
                "targets",
                "affected",
                "object_id",
                "job_id",
                "zone",
                "zone_id",
                "regions",
            ):
                value = fact.get(key)
                if isinstance(value, str) and value:
                    touched_ids.add(value)
                elif isinstance(value, (list, tuple, set)):
                    for item in value:
                        if item is not None:
                            touched_ids.add(str(item))
            for key in ("class_name", "object_class", "classes"):
                value = fact.get(key)
                if isinstance(value, str) and value:
                    touched_classes.add(value)
                elif isinstance(value, (list, tuple, set)):
                    for item in value:
                        if item is not None:
                            touched_classes.add(str(item))

            changed = False
            error: str | None = None
            apply_hook = getattr(profile, "apply_context_fact", None)
            if callable(apply_hook):
                try:
                    changed = bool(apply_hook(thought_world, fact))
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
            if not changed:
                invoke_hook = getattr(profile, "invoke_context_fact", None)
                if (
                    callable(invoke_hook)
                    and type(profile).invoke_context_fact
                    is not DomainProfile.invoke_context_fact
                ):
                    try:
                        changed = bool(invoke_hook(thought_world, fact))
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"

            state.injection_ids.append(fact_id)
            state.details.append(
                {
                    "id": fact_id,
                    "fact": fact,
                    "changed_world": changed,
                    "touched_objects": sorted(touched_ids),
                    "touched_classes": sorted(touched_classes),
                    "error": error,
                }
            )
            if not touched_ids and not touched_classes:
                state.touch_all = True
            else:
                state.touched_ids.update(touched_ids)
                state.touched_classes.update(touched_classes)

        return (
            state,
            state.injection_ids,
            state.details,
            state.touched_ids,
            state.touched_classes,
        )

    def _mark_context_affected(
        self,
        candidates: list[Candidate],
        world: WorldState,
        touched_ids: set[str],
        touched_classes: set[str],
        touch_all: bool,
    ) -> None:
        if touch_all:
            for cand in candidates:
                cand.context_changed = True
                cand.stale = True
            return
        for cand in candidates:
            values: set[str] = set()
            for value in cand.parameters.values():
                if isinstance(value, (str, int)):
                    values.add(str(value))
                elif isinstance(value, (list, tuple, set)):
                    values.update(str(item) for item in value)
            values.add(cand.action_id)
            affected = bool(values.intersection(touched_ids))
            if not affected and touched_classes:
                for oid in values:
                    obj = world.objects.get(oid)
                    if obj is not None and getattr(obj, "class_name", None) in touched_classes:
                        affected = True
                        break
            if affected:
                cand.context_changed = True
                cand.stale = True

    # -- hardening helpers -------------------------------------------------

    def _reseed_from_pruned(
        self,
        pruned_candidates: list[Candidate],
        world: WorldState,
        profile: DomainProfile,
        agent_id: str,
    ) -> list[Candidate]:
        """Regenerate candidates from the pruned set when all retained fail.

        Relaxes static preconditions for pruned candidates so the engine
        does not starve under tight caps (Section 8.3).
        """
        reseeded: list[Candidate] = []
        for cand in pruned_candidates:
            # Try with relaxed preconditions: keep candidates that were
            # pruned only due to cap, not hard infeasibility.
            new_cand = copy.deepcopy(cand)
            new_cand.feasible = True
            new_cand.rejection_reason = None
            new_cand.feasibility_confidence = 0.5
            reseeded.append(new_cand)
        # Sort by action_id for determinism.
        reseeded.sort(key=lambda c: c.action_id)
        return reseeded

    def _verify_projection(
        self,
        candidate: Candidate,
        world: WorldState,
        profile: DomainProfile,
        memory: MemorySystem,
        horizon: int,
        agent_id: str,
        now: float,
    ) -> bool:
        """Re-project the selected candidate on a fresh Thought Copy.

        Returns True if the projection still yields a feasible result,
        False if the result is unstable (context changed mid-thought).
        """
        try:
            cand_copy = copy.deepcopy(candidate)
            cand_copy.final_world = None
            cand_copy.collision_events = []
            cand_copy.projection = []
            _, projected = self._project_candidate(
                cand_copy,
                world,
                profile,
                memory,
                horizon,
                agent_id,
                now,
            )
            if cand_copy.final_world is None:
                return False
            self._evaluate_candidate(
                cand_copy, projected, profile, world.mode,
                self._unknown_policy(profile),
                self._cost_weights(profile),
            )
            return bool(cand_copy.feasible)
        except Exception:
            return False

    # -- main decision cycle ----------------------------------------------

    def decide(
        self,
        world: WorldState,
        profile: DomainProfile | None = None,
        trace_id: str = "trace_0",
        context_facts: Any = None,
    ) -> dict[str, Any]:
        """Run one full decision cycle and return a DecisionTrace dict."""
        profile = profile or self.profile
        self._projections_done = 0
        monotonic_start = time.monotonic()
        self._start_time = monotonic_start
        decision_timestamp = time.time()
        self._current_goals = list(world.goals)

        from core.signature import state_hash

        before_hash = state_hash(world, profile)
        snapshot_id = str(
            (world.context or {}).get("snapshot_id")
            or f"{world.world_id}:{before_hash[:16]}"
        )
        salience_weights = self._salience_weights(profile)
        cost_weights = self._cost_weights(profile)
        policy = self._unknown_policy(profile)
        threshold = float(
            (profile.configuration or {}).get(
                "abandonment_threshold", self.config.abandonment_threshold
            )
        )
        _original_horizon = self.config.horizon

        # Apply incoming context facts on a Thought Copy only.
        (
            context_state,
            injection_ids,
            injection_details,
            touched_ids,
            touched_classes,
        ) = self._apply_context_facts(world, profile, context_facts)
        thought_world = context_state.world
        touch_all = bool(getattr(context_state, "touch_all", False))

        # 1. Working memory admission.
        wm = self._admit_objects(
            thought_world, self.memory, decision_timestamp, salience_weights
        )

        # 3. Candidate generation (needed before associative chaining seeds).
        agent_id = self._current_agent_id(thought_world, profile)
        base_candidates, pruned_candidates, generation_stats = (
            self._generate_candidates(wm, thought_world, profile, agent_id)
        )
        if injection_ids:
            self._mark_context_affected(
                base_candidates,
                thought_world,
                touched_ids,
                touched_classes,
                touch_all,
            )

        # 2. Associative chaining through the memory index.
        chain = self._associative_chain(
            thought_world,
            wm,
            base_candidates,
            self.memory,
            decision_timestamp,
            before_hash,
        )

        # Block 4 hardening: infer intentions from agent behavior patterns.
        intentions = self._infer_intentions(
            thought_world, agent_id, profile, self.memory
        )

        # Mode graph traversal (Section 18.3 / 8.7).
        fallback: list[str] = []
        fallback_hook = getattr(profile, "fallback_modes", None)
        if callable(fallback_hook):
            try:
                fallback = [str(m) for m in (fallback_hook(world.mode) or [])]
            except Exception:
                fallback = []
        try:
            modes_to_try = reachable_modes(
                getattr(profile, "modes", {}) or {}, world.mode, fallback
            )
        except Exception:
            modes_to_try = [world.mode] + [
                m for m in fallback if m != world.mode
            ]

        selected: Candidate | None = None
        final_mode = world.mode
        reason = ""
        mode_attempts: list[dict[str, Any]] = []
        mode_switches: list[dict[str, Any]] = []
        abandoned_modes: list[str] = []
        fail_safe_result: dict[str, Any] = {}
        budget_exhausted = False
        final_attempt_candidates: list[Candidate] = []
        unknown_seen: set[str] = set()

        def budget_exhausted_now() -> bool:
            if (
                self.config.max_projections is not None
                and self._projections_done >= int(self.config.max_projections)
            ):
                return True
            if self.config.budget_ms is not None:
                elapsed_ms = (time.monotonic() - monotonic_start) * 1000.0
                if elapsed_ms >= float(self.config.budget_ms):
                    return True
            return False

        for mode_index, mode in enumerate(modes_to_try):
            mode_candidates = [
                copy.deepcopy(candidate) for candidate in base_candidates
            ]
            mode_projection_count = 0
            per_mode_budget = max(1, int(self.config.per_mode_projection_budget))

            evaluated: list[Candidate] = []
            stopped_by_budget = False

            for candidate in mode_candidates:
                if budget_exhausted_now():
                    budget_exhausted = True
                    stopped_by_budget = True
                    break
                candidate.final_world = None
                candidate.collision_events = []
                self._project_candidate(
                    candidate,
                    thought_world,
                    profile,
                    self.memory,
                    max(1, int(self.config.horizon)),
                    agent_id,
                    decision_timestamp,
                )
                mode_projection_count += 1
                if mode_projection_count >= per_mode_budget:
                    budget_exhausted = True
                    stopped_by_budget = True
                    break

                if candidate.final_world is not None:
                    self._evaluate_candidate(
                        candidate,
                        candidate.final_world,
                        profile,
                        mode,
                        policy,
                        cost_weights,
                    )
                    # Block 4 hardening: add social risk weight to cost.
                    social_risk = self._social_risk_weight(
                        thought_world, agent_id, candidate
                    )
                    candidate.cost = max(
                        0.0, min(1.0, float(candidate.cost) + social_risk * 0.3)
                    )
                    candidate.cost_breakdown[
                        "social_risk"
                    ] = round(social_risk, 6)
                else:
                    candidate.feasible = False
                    candidate.feasibility_confidence = 0.0
                    candidate.stale = False
                unknown_seen.update(candidate.unknown_objects)
                evaluated.append(candidate)
                if budget_exhausted_now():
                    budget_exhausted = True
                    stopped_by_budget = True
                    break

            final_attempt_candidates = evaluated

            if stopped_by_budget:
                feasible = [c for c in evaluated if c.feasible]
                attempt = {
                    "mode": mode,
                    "candidates": [
                        c.to_trace() for c in evaluated
                    ],
                    "feasible_count": len(feasible),
                    "abandoned": not bool(feasible),
                    "abandon_reason": (
                        "budget exhausted"
                        if feasible
                        else "budget exhausted before any feasible candidate"
                    ),
                    "budget_exhausted": True,
                }
                mode_attempts.append(attempt)
                if feasible:
                    selected = min(feasible, key=lambda c: c.sort_key())
                    final_mode = mode
                    reason = (
                        f"budget exhausted after {self._projections_done} "
                        f"projection(s); selected {selected.action_id} in "
                        f"{mode} mode"
                    )
                break

            abandon, abandon_reason = self._should_abandon(
                evaluated, profile, threshold
            )
            feasible = [c for c in evaluated if c.feasible]
            attempt = {
                "mode": mode,
                "candidates": [c.to_trace() for c in evaluated],
                "feasible_count": len(feasible),
                "abandoned": abandon,
                "abandon_reason": abandon_reason if abandon else "",
                "budget_exhausted": False,
            }
            mode_attempts.append(attempt)

            if abandon:
                abandoned_modes.append(mode)
                if mode_index + 1 < len(modes_to_try):
                    next_mode = modes_to_try[mode_index + 1]
                    mode_switches.append(
                        {
                            "from": mode,
                            "to": next_mode,
                            "reason": abandon_reason,
                            "rejected_mode": mode,
                            "rejected_candidates": [
                                c.action_id
                                for c in evaluated
                                if not c.feasible
                            ],
                            "feasible_but_abandoned": [
                                c.action_id for c in feasible
                            ],
                        }
                    )
                else:
                    reason = abandon_reason
                continue

            selected = min(feasible, key=lambda c: c.sort_key())
            final_mode = mode
            reason = (
                f"selected {selected.action_id} in {mode} mode "
                f"(violation={selected.total_violation:.6f}, "
                f"cost={selected.cost:.6f})"
            )
            break

        # Hardening: if no candidate succeeded and pruned reseed is on,
        # retry with pruned candidates (relaxed preconditions).
        if selected is None and self.config.pruned_reseed and pruned_candidates:
            reseeded = self._reseed_from_pruned(
                pruned_candidates, thought_world, profile, agent_id
            )
            if reseeded:
                base_candidates = list(base_candidates) + reseeded
                generation_stats["pruned_reseeded"] = len(reseeded)
                # Regenerate mode attempts with reseeded candidates
                selected = None
                final_mode = world.mode
                reason = ""
                mode_attempts = []
                mode_switches = []
                abandoned_modes = []
                fail_safe_result = {}
                budget_exhausted = False
                final_attempt_candidates = []
                unknown_seen = set()
                for mode_index, mode in enumerate(modes_to_try):
                    mode_candidates = [
                        copy.deepcopy(candidate) for candidate in base_candidates
                    ]
                    evaluated: list[Candidate] = []
                    stopped_by_budget = False
                    mode_projection_count = 0
                    per_mode_budget = max(1, int(self.config.per_mode_projection_budget))
                    for candidate in mode_candidates:
                        if budget_exhausted_now():
                            budget_exhausted = True
                            stopped_by_budget = True
                            break
                        candidate.final_world = None
                        candidate.collision_events = []
                        self._project_candidate(
                            candidate,
                            thought_world,
                            profile,
                            self.memory,
                            max(1, int(self.config.horizon)),
                            agent_id,
                            decision_timestamp,
                        )
                        mode_projection_count += 1
                        if mode_projection_count >= per_mode_budget:
                            budget_exhausted = True
                            stopped_by_budget = True
                            break
                        if candidate.final_world is not None:
                            self._evaluate_candidate(
                                candidate,
                                candidate.final_world,
                                profile,
                                mode,
                                policy,
                                cost_weights,
                            )
                        else:
                            candidate.feasible = False
                            candidate.feasibility_confidence = 0.0
                            candidate.stale = False
                        unknown_seen.update(candidate.unknown_objects)
                        evaluated.append(candidate)
                        if budget_exhausted_now():
                            budget_exhausted = True
                            stopped_by_budget = True
                            break
                    final_attempt_candidates = evaluated

                    if stopped_by_budget:
                        feasible = [c for c in evaluated if c.feasible]
                        attempt = {
                            "mode": mode,
                            "candidates": [c.to_trace() for c in evaluated],
                            "feasible_count": len(feasible),
                            "abandoned": not bool(feasible),
                            "abandon_reason": (
                                "budget exhausted"
                                if feasible
                                else "budget exhausted before any feasible candidate"
                            ),
                            "budget_exhausted": True,
                        }
                        mode_attempts.append(attempt)
                        if feasible:
                            selected = min(feasible, key=lambda c: c.sort_key())
                            final_mode = mode
                            reason = (
                                f"budget exhausted after {self._projections_done} "
                                f"projection(s); selected {selected.action_id} in "
                                f"{mode} mode"
                            )
                            break

                    abandon, abandon_reason = self._should_abandon(
                        evaluated, profile, threshold
                    )
                    feasible = [c for c in evaluated if c.feasible]
                    attempt = {
                        "mode": mode,
                        "candidates": [c.to_trace() for c in evaluated],
                        "feasible_count": len(feasible),
                        "abandoned": abandon,
                        "abandon_reason": abandon_reason if abandon else "",
                        "budget_exhausted": False,
                    }
                    mode_attempts.append(attempt)

                    if abandon:
                        abandoned_modes.append(mode)
                        if mode_index + 1 < len(modes_to_try):
                            next_mode = modes_to_try[mode_index + 1]
                            mode_switches.append({
                                "from": mode,
                                "to": next_mode,
                                "reason": abandon_reason,
                                "rejected_mode": mode,
                                "rejected_candidates": [
                                    c.action_id
                                    for c in evaluated
                                    if not c.feasible
                                ],
                                "feasible_but_abandoned": [
                                    c.action_id for c in feasible
                                ],
                            })
                        else:
                            reason = abandon_reason
                        continue

                    selected = min(feasible, key=lambda c: c.sort_key())
                    final_mode = mode
                    reason = (
                        f"selected {selected.action_id} in {mode} mode "
                        f"(violation={selected.total_violation:.6f}, "
                        f"cost={selected.cost:.6f})"
                    )
                    break

        # Hardening: iterative deepening - if no feasible candidate and
        # iterative deepening is enabled, increase horizon and retry.
        if selected is None and self.config.iterative_deepening:
            if not hasattr(self, '_ide_iteration'):
                self._ide_iteration = 0
            if self._ide_iteration < self.config.max_iterations - 1:
                self._ide_iteration += 1
                self.config.horizon = min(
                    self.config.horizon + 1,
                    self.config.max_iterations * 4,
                )
                # Re-project existing base_candidates with deeper horizon
                deeper_selected = None
                deeper_final_mode = world.mode
                deeper_reason = ""
                deeper_attempts = []
                deeper_unknown_seen = set()
                for mode_index, mode in enumerate(modes_to_try):
                    deeper_mode_candidates = [
                        copy.deepcopy(candidate) for candidate in base_candidates
                    ]
                    deeper_evaluated: list[Candidate] = []
                    deeper_stopped = False
                    deeper_mode_count = 0
                    deeper_per_mode = max(1, int(self.config.per_mode_projection_budget))
                    for candidate in deeper_mode_candidates:
                        if budget_exhausted_now():
                            budget_exhausted = True
                            deeper_stopped = True
                            break
                        candidate.final_world = None
                        candidate.collision_events = []
                        self._project_candidate(
                            candidate,
                            thought_world,
                            profile,
                            self.memory,
                            max(1, int(self.config.horizon)),
                            agent_id,
                            decision_timestamp,
                        )
                        deeper_mode_count += 1
                        if deeper_mode_count >= deeper_per_mode:
                            budget_exhausted = True
                            deeper_stopped = True
                            break
                        if candidate.final_world is not None:
                            self._evaluate_candidate(
                                candidate,
                                candidate.final_world,
                                profile,
                                mode,
                                policy,
                                cost_weights,
                            )
                        else:
                            candidate.feasible = False
                            candidate.feasibility_confidence = 0.0
                            candidate.stale = False
                        deeper_unknown_seen.update(candidate.unknown_objects)
                        deeper_evaluated.append(candidate)
                        if budget_exhausted_now():
                            budget_exhausted = True
                            deeper_stopped = True
                            break
                    if deeper_stopped:
                        deeper_feasible = [c for c in deeper_evaluated if c.feasible]
                        if deeper_feasible:
                            deeper_selected = min(deeper_feasible, key=lambda c: c.sort_key())
                            deeper_final_mode = mode
                            deeper_reason = (
                                f"iterative deepening: selected "
                                f"{deeper_selected.action_id} in {mode} mode"
                            )
                            break
                        continue
                    abandon, _ = self._should_abandon(deeper_evaluated, profile, threshold)
                    deeper_feasible = [c for c in deeper_evaluated if c.feasible]
                    if abandon:
                        continue
                    deeper_selected = min(deeper_feasible, key=lambda c: c.sort_key())
                    deeper_final_mode = mode
                    deeper_reason = (
                        f"iterative deepening: selected "
                        f"{deeper_selected.action_id} in {mode} mode "
                        f"(violation={deeper_selected.total_violation:.6f}, "
                        f"cost={deeper_selected.cost:.6f})"
                    )
                    break
                if deeper_selected is not None:
                    selected = deeper_selected
                    final_mode = deeper_final_mode
                    reason = deeper_reason
                    final_attempt_candidates = deeper_evaluated
                    unknown_seen = deeper_unknown_seen
                # Reset iteration counter for next decide call
                self._ide_iteration = 0
                # Restore horizon
                self.config.horizon = _original_horizon if '_original_horizon' in dir() else self.config.horizon

        # 8. Fail-safe if nothing works.
        if selected is None:
            # Block 4 hardening: safe-default fallback before fail-safe.
            # Return the lowest-risk candidate instead of freezing immediately.
            # Opt-in via EngineConfig(safe_default_fallback=True); defaults to
            # False so existing fail-safe behavior is preserved.
            safe_default = None
            if self.config.safe_default_fallback:
                safe_default = self._safe_default_fallback(
                    final_attempt_candidates, profile, thought_world, agent_id
                )
            if safe_default is not None:
                selected = safe_default
                final_mode = world.mode
                reason = (
                    f"safe-default: selected {selected.action_id} "
                    f"(violation={selected.total_violation:.6f}, "
                    f"cost={selected.cost:.6f})"
                )
            else:
                if not reason:
                    if mode_attempts:
                        reason = str(
                            mode_attempts[-1].get("abandon_reason")
                            or "no feasible candidate in any mode"
                        )
                    else:
                        reason = "no feasible candidate in any mode"
                partial_trace = {
                    "trace_id": trace_id,
                    "domain": world.domain,
                    "mode": world.mode,
                    "reason": reason,
                    "budget_exhausted": budget_exhausted,
                }
                fail_safe_result = self._invoke_fail_safe(
                    profile, thought_world, partial_trace, reason
                )
                if "message" in fail_safe_result:
                    reason = (
                        f"{reason}; fail-safe: {fail_safe_result['message']}"
                    )

        # 9. Build trace.
        elapsed = time.monotonic() - monotonic_start
        elapsed_ms = elapsed * 1000.0

        goal_stack = GoalStack(list(thought_world.goals))
        goal_summary = goal_stack.summary()
        # Block 4 hardening: merge domain intentions with computed intentions.
        derived_intentions = derive_intentions(
            thought_world, agent_id, profile, self.memory
        )
        intentions = list(intentions) + [
            d for d in derived_intentions if d not in intentions
        ]
        selected_candidate_ids: set[str] = set()
        constraints_overridden: list[str] = []
        if selected is not None:
            selected_candidate_ids.add(selected.action_id)
            for record in selected.constraints:
                if not record.get("hard") and float(
                    record.get("violation", 0.0)
                ) > 0.0:
                    cid = str(record.get("id", ""))
                    if cid and cid not in constraints_overridden:
                        constraints_overridden.append(cid)
        constraints_overridden.sort()

        plugin_versions = {
            str(k): v
            for k, v in (
                (profile.configuration or {}).get("plugin_versions", {}) or {}
            ).items()
        }
        config_payload = {
            "domain": profile.name,
            "modes": modes_to_try,
            "threshold": threshold,
            "horizon": self.config.horizon,
            "salience_weights": salience_weights,
            "cost_weights": cost_weights,
            "unknown_policy": policy.to_dict(),
        }
        configuration_hash = hashlib.sha256(
            json.dumps(config_payload, sort_keys=True, default=str).encode(
                "utf-8"
            )
        ).hexdigest()[:16]

        trace = DecisionTrace(
            trace_id=trace_id,
            timestamp=decision_timestamp,
            domain=world.domain,
            snapshot_id=snapshot_id,
            world_state_hash=before_hash,
            mode=world.mode,
            goal_summary=goal_summary,
            working_memory=list(wm.objects.keys()),
            working_memory_details=wm.details(),
            activation_chain=chain,
            candidates=[
                candidate.to_trace()
                for candidate in final_attempt_candidates
            ],
            selected=selected.action_id if selected is not None else None,
            selection_key=(
                selected.sort_key() if selected is not None else None
            ),
            reason=reason,
            context_injections=injection_ids,
            context_injection_details=injection_details,
            constraints_overridden=constraints_overridden,
            mode_switches=mode_switches,
            abandoned_modes=abandoned_modes,
            unknown_objects=sorted(unknown_seen),
            unknown_policy_applied=policy.mode,
            budget={
                "limit_ms": self.config.budget_ms,
                "elapsed_ms": round(elapsed_ms, 3),
                "projections": self._projections_done,
                "max_projections": self.config.max_projections,
                "exhausted": budget_exhausted,
                "budget_exhausted": budget_exhausted,
            },
            budget_exhausted=budget_exhausted,
            fail_safe=fail_safe_result,
            weights={
                "salience": salience_weights,
                "cost": cost_weights,
                "abandonment_threshold": threshold,
            },
            plugin_versions=plugin_versions,
            final_mode=final_mode,
            candidate_generation=generation_stats,
            mode_attempts=mode_attempts,
            intentions=intentions,
            configuration_hash=configuration_hash,
        )

        trace_dict = trace.to_dict()
        trace_dict["pruned_candidates"] = [
            candidate.to_trace() for candidate in pruned_candidates
        ]

        # Compute after-state hash on a copy; never mutate the original world.
        after_world = copy_world(thought_world)
        if selected is not None:
            try:
                self._apply_action_dict(
                    after_world,
                    self._candidate_to_dict(selected),
                    profile,
                )
            except Exception:
                after_world = copy_world(thought_world)
        after_hash = state_hash(after_world, profile)

        # 10. Every decision creates and stores an Episode (Section 9.1).
        if selected is not None:
            outcome = "success"
        elif fail_safe_result.get("invoked"):
            outcome = "fail_safe"
        elif not base_candidates and not mode_attempts:
            outcome = "no_op"
        else:
            outcome = "failure"

        agent_observations: list[dict[str, Any]] = []
        self_actions: list[dict[str, Any]] = []
        if selected is not None:
            self_actions.append(
                {
                    "agent_id": selected.agent_id,
                    "state_hash": before_hash,
                    "action": selected.schema,
                    "action_id": selected.action_id,
                    "parameters": copy.deepcopy(selected.parameters),
                    "outcome": outcome,
                }
            )
            for step in selected.projection:
                for opp_id, pred in sorted(
                    (step.get("agent_predictions") or {}).items()
                ):
                    if opp_id == selected.agent_id:
                        continue
                    agent_observations.append(
                        {
                            "agent_id": str(opp_id),
                            "state_hash": str(
                                step.get("world_state_hash", "")
                            ),
                            "action": str(
                                pred.get("schema")
                                or pred.get("action_id")
                                or "action"
                            ),
                            "outcome": outcome,
                            "pattern_key": str(
                                step.get("world_state_hash", "")
                            ),
                            "basis": pred.get("basis", "fallback"),
                        }
                    )

        compact_objects: list[dict[str, Any]] = []
        for oid in sorted(thought_world.objects):
            obj = thought_world.objects[oid]
            compact_objects.append(
                {
                    "id": obj.id,
                    "class_name": obj.class_name,
                    "class_type": getattr(obj, "class_type", "object"),
                    "agent_id": getattr(obj, "agent_id", None),
                    "domain_state": copy.deepcopy(
                        getattr(obj, "domain_state", {})
                    ),
                }
            )

        thought_chain: list[dict[str, Any]] = []
        for link in chain:
            thought_chain.append(dict(link))
        for record in injection_details:
            thought_chain.append(
                {
                    "kind": "context_injection",
                    "id": record.get("id"),
                    "changed_world": record.get("changed_world"),
                }
            )
        for attempt in mode_attempts:
            for cand_record in attempt.get("candidates", []):
                thought_chain.append(
                    {
                        "kind": "candidate_evaluation",
                        "mode": attempt.get("mode"),
                        "action_id": cand_record.get("action_id"),
                        "feasible": cand_record.get("feasible"),
                        "rejection_reason": cand_record.get(
                            "rejection_reason"
                        ),
                    }
                )

        context_tags: list[str] = [
            str(thought_world.mode),
            str(final_mode),
        ]
        raw_tags = (thought_world.context or {}).get("tags") or (
            thought_world.context or {}
        ).get("context_tags")
        if isinstance(raw_tags, (list, tuple, set)):
            for tag in sorted(str(t) for t in raw_tags):
                if tag not in context_tags:
                    context_tags.append(tag)
        for fact_id in injection_ids:
            if fact_id not in context_tags:
                context_tags.append(fact_id)

        concept_versions = {}
        raw_versions = (world.context or {}).get("concept_versions")
        if isinstance(raw_versions, dict):
            concept_versions = {
                str(k): int(v) for k, v in raw_versions.items()
            }

        episode_id = f"ep_{len(self.memory.episodes) + 1:06d}"
        episode = Episode(
            id=episode_id,
            schema_version=1,
            timestamp=decision_timestamp,
            domain=world.domain,
            mode=final_mode,
            world_state_before_hash=before_hash,
            world_state_after_hash=after_hash,
            object_snapshot=compact_objects,
            thought_chain=thought_chain,
            agent_observations=agent_observations,
            self_actions=self_actions,
            context_tags=context_tags,
            outcome=outcome,
            rejection_reason=(
                None if selected is not None else (reason or "no feasible action")
            ),
            concept_versions=concept_versions,
            decision_trace_id=trace_id,
            learning_weight=1.0,
        )
        self.memory.add_episode(episode)

        return trace_dict


# Context-injection accumulator returned by ``_apply_context_facts``.
@dataclass
class WorkingState:
    world: Any = None
    touched_ids: set[str] = field(default_factory=set)
    touched_classes: set[str] = field(default_factory=set)
    touch_all: bool = False
    injection_ids: list[str] = field(default_factory=list)
    details: list[dict[str, Any]] = field(default_factory=list)

# Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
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
    deductions: list[dict[str, Any]] = field(default_factory=list)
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
            "deductions": copy.deepcopy(self.deductions),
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
    discrepancy_ids: list[str] = field(default_factory=list)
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
    induction: dict[str, Any] = field(default_factory=dict)
    deductions: dict[str, Any] = field(default_factory=dict)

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
            "discrepancy_ids": self.discrepancy_ids,
            "weights": self.weights,
            "plugin_versions": self.plugin_versions,
            "configuration_hash": self.configuration_hash,
            "candidate_generation": self.candidate_generation,
            "mode_attempts": self.mode_attempts,
            "intentions": self.intentions,
            "induction": self.induction,
            "deductions": self.deductions,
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
        enable_inductive_generalisation: bool = False,
        max_induction_layers: int = 3,
        induction_budget_ms: float | None = None,
        enable_thought_deductions: bool = False,
        max_deduction_passes: int = 2,
        max_deduction_layers: int = 3,
        max_deduction_bindings: int = 256,
        include_provisional_deductions: bool = True,
        enable_auto_composition: bool = False,
        max_auto_compositions: int = 8,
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
        self.enable_inductive_generalisation = bool(
            enable_inductive_generalisation
        )
        self.max_induction_layers = max(0, int(max_induction_layers))
        self.induction_budget_ms = induction_budget_ms
        self.enable_thought_deductions = bool(enable_thought_deductions)
        self.max_deduction_passes = max(1, int(max_deduction_passes))
        self.max_deduction_layers = max(0, int(max_deduction_layers))
        self.max_deduction_bindings = max(0, int(max_deduction_bindings))
        self.include_provisional_deductions = bool(
            include_provisional_deductions
        )
        self.enable_auto_composition = bool(enable_auto_composition)
        self.max_auto_compositions = max(0, int(max_auto_compositions))


class ThoughtEngine:
    """The thinking loop (Section 8)."""

    def __init__(
        self,
        profile: DomainProfile,
        memory: MemorySystem,
        config: EngineConfig | None = None,
        resolver: ConflictResolver | None = None,
        book: Any = None,
    ) -> None:
        self.profile = profile
        self.memory = memory
        self.book = book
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
        self._inductions_done = 0
        self._induction_elapsed_ms = 0.0
        self._induction_records: list[dict[str, Any]] = []
        self._induction_discrepancy_ids: list[str] = []
        self._induction_keys: set[tuple[str, str, str]] = set()
        self._deduction_records: list[dict[str, Any]] = []
        self._auto_composed_records: list[dict[str, Any]] = []
        self._deduction_bindings_truncated = 0
        self._current_trace_id: str | None = None
        self._current_episode_id: str | None = None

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

        projected.step += 1
        projected.timestamp += projected.time_step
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
        step1_record: dict[str, Any] = {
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
        if self.config.enable_thought_deductions:
            self._run_thought_deduction_cycle(
                projected, profile, candidate, 1, step1_record
            )
            step1_record["world_state_hash"] = self._hash_state(projected)
        steps.append(step1_record)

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

                # --- Runtime inductive generalisation during interaction ---
                if self.config.enable_inductive_generalisation:
                    within_budget = (
                        self.config.induction_budget_ms is None
                        or self._induction_elapsed_ms
                        < float(self.config.induction_budget_ms)
                    )
                    if within_budget:
                        _t0 = time.perf_counter()
                        self._try_induce_interaction(
                            projected,
                            agent_id,
                            opponent_id,
                            memory,
                            getattr(world, "domain", "") or "engine",
                            now,
                        )
                        self._induction_elapsed_ms += (
                            time.perf_counter() - _t0
                        ) * 1000.0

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
            step_record: dict[str, Any] = {
                "step": step,
                "world_state_hash": state_hash,
                "agent_predictions": step_predictions,
                "events": [],
                "memories": step_memories,
            }
            if self.config.enable_thought_deductions:
                self._run_thought_deduction_cycle(
                    projected, profile, candidate, step, step_record
                )
                step_record["world_state_hash"] = self._hash_state(projected)
            steps.append(step_record)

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

    # -- runtime inductive generalisation -----------------------------------

    def _try_induce_interaction(
        self,
        projected: WorldState,
        ego_agent_id: str,
        opponent_agent_id: str,
        memory: Any,
        domain: str,
        decision_timestamp: float,
    ) -> None:
        """Attempt to induce a concept from an observed agent interaction.

        Called during projection when two agents interact.  Collects the ego
        and opponent objects plus any objects they relate to, then runs
        inductive generalisation.  If the induced concept has no executable
        rule, it is logged as a discrepancy but NOT acted upon.

        Respects ``max_induction_layers``, ``induction_budget_ms``, and
        deduplicates repeated interactions within one decision cycle.
        """
        if not self.config.enable_inductive_generalisation:
            return
        if self.book is None:
            return

        # Collect interacting objects: objects owned by ego/opponent agents
        # (or keyed directly by agent id) plus their relation targets.
        interacting: dict[str, Object] = {}
        for aid in (ego_agent_id, opponent_agent_id):
            for oid, obj in projected.objects.items():
                if oid == aid or getattr(obj, "agent_id", None) == aid:
                    interacting[oid] = obj
        if not interacting:
            return
        for obj in list(interacting.values()):
            relations = obj.relations or {}
            for _rel_name, targets in relations.items():
                if not isinstance(targets, (list, tuple, set)):
                    continue
                for t in targets:
                    t_obj = projected.objects.get(t)
                    if t_obj is not None and t not in interacting:
                        interacting[t] = t_obj

        if len(interacting) < 2:
            return

        classes = sorted({o.class_name for o in interacting.values()})
        label = "_".join(classes).upper() + "_INTERACTION"
        key = (str(ego_agent_id), str(opponent_agent_id), label)
        if key in self._induction_keys:
            return
        self._induction_keys.add(key)

        steps = list(range(1, int(projected.step) + 1)) or None

        from core.generalize import induce_from_interaction

        result = induce_from_interaction(
            objects=interacting,
            label=label,
            book=self.book,
            steps=steps,
            max_layers=self.config.max_induction_layers,
            memory=memory,
            domain=domain,
            decision_trace_id=self._current_trace_id,
            episode_id=self._current_episode_id,
        )
        if not result.get("induced"):
            return

        concept = result["concept"]
        record = {
            "name": concept.name,
            "label": label,
            "layer_index": concept.layer_index,
            "layer": concept.layer,
            "parent_concept": concept.parent_concept,
            "concept_chain": list(concept.concept_chain or []),
            "status": concept.status,
            "has_rule": bool(result.get("has_rule")),
            "logged_unruled": bool(result.get("logged_unruled")),
            "discrepancy_id": result.get("discrepancy_id"),
            "objects": sorted(interacting.keys()),
            "decision_timestamp": decision_timestamp,
        }
        self._induction_records.append(record)
        self._inductions_done += 1
        if result.get("logged_unruled") and result.get("discrepancy_id"):
            self._induction_discrepancy_ids.append(result["discrepancy_id"])

    # -- bidirectional thought-copy deductions ------------------------------

    @staticmethod
    def _concept_role_names(concept: Any) -> list[str]:
        """Return the ordered role names needed to bind a concept."""
        spec = getattr(concept, "recognizer_spec", None)
        if isinstance(spec, dict):
            if spec.get("roles"):
                return [str(r) for r in spec["roles"]]
            if spec:
                # Teacher-compiled rule specs are single-object rules.
                return ["obj_1"]
        composition = getattr(concept, "composition", None)
        if isinstance(composition, dict):
            params = composition.get("parameters") or {}
            role_map = params.get("role_map") if isinstance(params, dict) else None
            if isinstance(role_map, dict):
                roles: set[str] = set()
                for mapping in role_map.values():
                    if isinstance(mapping, dict):
                        roles.update(str(gr) for gr in mapping.values())
                if roles:
                    return sorted(roles)
        slots = int(getattr(concept, "object_slots", 0) or 0)
        if slots > 0:
            return [f"obj_{i + 1}" for i in range(slots)]
        # Rule/composition concepts without explicit slots default to one slot.
        return ["obj_1"]

    def _run_thought_deduction_cycle(
        self,
        projected: WorldState,
        profile: DomainProfile,
        candidate: Candidate,
        step: int,
        step_record: dict[str, Any],
    ) -> None:
        """Run bounded bidirectional world <-> deduction passes on a Thought Copy.

        Each pass:
          1. Calls ``profile.derive_relations(projected)`` so spatiotemporal
             relations reflect the current Thought Copy state.
          2. Evaluates executable concepts in ``self.book`` against object
             bindings (including passive objects such as walls/barriers).
          3. Records matches on ``projected.deductions``, ``candidate.deductions``,
             ``step_record["deductions"]``, and ``self._deduction_records``.
          4. For ``status == "active"`` (human-promoted) concepts only, calls
             ``profile.apply_deduction_effect(projected, record)``.  Provisional
             concepts are read-only observations and never mutate the world.
          5. Repeats up to ``config.max_deduction_passes`` whenever an active
             effect changed the world so chained deductions can fire.
        """
        if not self.config.enable_thought_deductions:
            return
        if self.book is None:
            return

        concepts_dict = getattr(self.book, "concepts", {}) or {}
        if not concepts_dict:
            return

        import itertools
        from core.generalize import (
            concept_has_executable_rule,
            evaluate_concept_chain,
        )

        max_bindings = self.config.max_deduction_bindings
        seen_in_step: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
        applied_in_step: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
        step_deductions: list[dict[str, Any]] = []

        # Order atomic/deduced concepts before composed concepts deterministically.
        candidate_concepts = []
        for concept in concepts_dict.values():
            status = getattr(concept, "status", "provisional")
            if status not in ("active", "provisional"):
                continue
            if (
                status == "provisional"
                and not self.config.include_provisional_deductions
            ):
                continue
            has_comp = isinstance(getattr(concept, "composition", None), dict) and bool(
                concept.composition.get("bases")
            )
            has_rule = concept_has_executable_rule(concept)
            if not (has_rule or has_comp):
                continue
            candidate_concepts.append(concept)

        candidate_concepts.sort(
            key=lambda c: (
                1 if getattr(c, "composition", None) else 0,
                int(getattr(c, "layer_index", 0) or 0),
                str(getattr(c, "name", "")),
            )
        )
        if not candidate_concepts:
            return

        derive_fn = getattr(profile, "derive_relations", None)
        effect_fn = getattr(profile, "apply_deduction_effect", None)

        for pass_idx in range(1, self.config.max_deduction_passes + 1):
            # 1. World -> Deduction: refresh spatiotemporal relations.
            if callable(derive_fn):
                try:
                    derive_fn(projected)
                except Exception as exc:
                    step_record.setdefault("events", []).append(
                        {
                            "type": "deduction_error",
                            "stage": "derive_relations",
                            "step": step,
                            "pass": pass_idx,
                            "exception_type": type(exc).__name__,
                            "message": str(exc),
                        }
                    )

            world_changed = False
            pass_records: list[tuple[tuple[str, tuple[tuple[str, str], ...]], dict[str, Any]]] = []
            obj_ids = sorted(projected.objects.keys())

            for concept in candidate_concepts:
                roles = self._concept_role_names(concept)
                if not roles or len(roles) > len(obj_ids):
                    continue

                bindings_checked = 0
                truncated = False
                for combo in itertools.permutations(obj_ids, len(roles)):
                    if max_bindings and bindings_checked >= max_bindings:
                        truncated = True
                        break
                    bindings_checked += 1
                    obj_map = {role: oid for role, oid in zip(roles, combo)}
                    key = (concept.name, tuple(sorted(obj_map.items())))
                    if key in seen_in_step:
                        continue

                    bound_objs = {
                        role: projected.objects[oid]
                        for role, oid in obj_map.items()
                    }
                    try:
                        matched, chain_trace = evaluate_concept_chain(
                            concept,
                            bound_objs,
                            self.book,
                            max_layers=self.config.max_deduction_layers,
                        )
                    except Exception as exc:
                        step_record.setdefault("events", []).append(
                            {
                                "type": "deduction_error",
                                "stage": "evaluate_concept_chain",
                                "concept": concept.name,
                                "step": step,
                                "pass": pass_idx,
                                "exception_type": type(exc).__name__,
                                "message": str(exc),
                            }
                        )
                        continue

                    if not matched:
                        continue

                    seen_in_step.add(key)
                    record: dict[str, Any] = {
                        "concept": concept.name,
                        "layer": getattr(concept, "layer", "deduced"),
                        "layer_index": int(getattr(concept, "layer_index", 0) or 0),
                        "status": getattr(concept, "status", "provisional"),
                        "objects": obj_map,
                        "step": step,
                        "pass": pass_idx,
                        "chain_trace": list(chain_trace),
                        "effect_applied": False,
                        "source": "deduction",
                    }
                    pass_records.append((key, record))

                if truncated:
                    self._deduction_bindings_truncated += 1
                    step_record.setdefault("events", []).append(
                        {
                            "type": "deduction_binding_truncated",
                            "concept": concept.name,
                            "step": step,
                            "pass": pass_idx,
                            "max_bindings": max_bindings,
                        }
                    )

            # 4. Deduction -> World (synchronous end-of-pass): ONLY active
            # (human-promoted) concepts can mutate the Thought Copy so pass
            # results never depend on concept iteration order.
            for key, record in pass_records:
                if (
                    record["status"] == "active"
                    and key not in applied_in_step
                    and callable(effect_fn)
                ):
                    try:
                        changed = bool(effect_fn(projected, record))
                    except Exception as exc:
                        changed = False
                        step_record.setdefault("events", []).append(
                            {
                                "type": "deduction_error",
                                "stage": "apply_deduction_effect",
                                "concept": record["concept"],
                                "step": step,
                                "pass": pass_idx,
                                "exception_type": type(exc).__name__,
                                "message": str(exc),
                            }
                        )
                    if changed:
                        record["effect_applied"] = True
                        applied_in_step.add(key)
                        world_changed = True

                # Record inside the Thought Copy and trace structures.
                projected.deductions.append(copy.deepcopy(record))
                candidate.deductions.append(copy.deepcopy(record))
                step_deductions.append(copy.deepcopy(record))
                trace_entry = copy.deepcopy(record)
                trace_entry["action_id"] = candidate.action_id
                self._deduction_records.append(trace_entry)

            if not world_changed:
                break

        if step_deductions:
            step_record["deductions"] = step_deductions

        # Optional auto-composition: propose provisional AND concepts from
        # co-occurring matches in this step that share an object ID.
        if (
            self.config.enable_auto_composition
            and step_deductions
            and len(self._auto_composed_records) < self.config.max_auto_compositions
        ):
            from core.generalize import compose_concepts_from_matches

            remaining = (
                self.config.max_auto_compositions
                - len(self._auto_composed_records)
            )
            # Propose only: the shared ObjectBook is never mutated during
            # projection. Proposals stay provisional on the trace until a
            # human reviews/commits them.
            newly_composed = compose_concepts_from_matches(
                step_deductions,
                self.book,
                max_compositions=remaining,
                add_to_book=False,
                existing_proposals=self._auto_composed_records,
            )
            for comp_rec in newly_composed:
                comp_entry = dict(comp_rec)
                comp_entry["step"] = step
                comp_entry["action_id"] = candidate.action_id
                self._auto_composed_records.append(comp_entry)
                step_record.setdefault("auto_composed", []).append(
                    copy.deepcopy(comp_entry)
                )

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
        self._current_trace_id = trace_id
        self._inductions_done = 0
        self._induction_elapsed_ms = 0.0
        self._induction_records = []
        self._induction_discrepancy_ids = []
        self._induction_keys = set()
        self._deduction_records = []
        self._auto_composed_records = []
        self._deduction_bindings_truncated = 0
        decision_timestamp = time.time()
        self._current_goals = list(world.goals)

        from core.signature import state_hash

        before_hash = state_hash(world, profile)
        snapshot_id = str(
            (world.context or {}).get("snapshot_id")
            or f"{world.world_id}:{before_hash[:16]}"
        )
        episode_id = f"ep_{len(self.memory.episodes) + 1:06d}"
        self._current_episode_id = episode_id
        discrepancy_ids: list[str] = []

        def log_discrepancy(
            kind: str,
            severity: str = "warning",
            expected: dict[str, Any] | None = None,
            actual: dict[str, Any] | None = None,
            context: dict[str, Any] | None = None,
        ) -> str | None:
            try:
                record = self.memory.log_discrepancy(
                    domain=world.domain,
                    kind=kind,
                    severity=severity,
                    episode_id=episode_id,
                    decision_trace_id=trace_id,
                    expected=expected,
                    actual=actual,
                    context=context,
                )
            except Exception:
                return None
            record_id = getattr(record, "id", None)
            if record_id and record_id not in discrepancy_ids:
                discrepancy_ids.append(record_id)
            return record_id

        reader_errors = (world.context or {}).get("reader_errors")
        if isinstance(reader_errors, (list, tuple)) and reader_errors:
            log_discrepancy(
                "reader_failure",
                "warning",
                expected={"reader_errors": []},
                actual={"reader_errors": list(reader_errors)},
                context={
                    "state_hash": before_hash,
                    "mode": world.mode,
                    "source": "world_context",
                },
            )
        elif isinstance(reader_errors, str) and reader_errors:
            log_discrepancy(
                "reader_failure",
                "warning",
                expected={"reader_errors": []},
                actual={"reader_errors": [reader_errors]},
                context={
                    "state_hash": before_hash,
                    "mode": world.mode,
                    "source": "world_context",
                },
            )
        disputed_objects = [
            {
                "id": oid,
                "class_name": getattr(world.objects[oid], "class_name", ""),
            }
            for oid in sorted(world.objects)
            if getattr(world.objects[oid], "state", "KNOWN") == "DISPUTED"
        ]
        if disputed_objects:
            log_discrepancy(
                "misclassification",
                "warning",
                expected={"status": "KNOWN"},
                actual={"status": "DISPUTED", "objects": disputed_objects},
                context={
                    "state_hash": before_hash,
                    "mode": world.mode,
                    "object_ids": [
                        item["id"] for item in disputed_objects
                    ],
                },
            )
        salience_weights = self._salience_weights(profile)
        cost_weights = self._cost_weights(profile)
        policy = self._unknown_policy(profile)
        threshold = float(
            (profile.configuration or {}).get(
                "abandonment_threshold", self.config.abandonment_threshold
            )
        )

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

        # Log projection/conflict-resolver/prediction-hook errors per mode.
        seen_projection_events: set[tuple[Any, ...]] = set()
        for attempt in mode_attempts:
            for cand_record in attempt.get("candidates", []) or []:
                for step_record in cand_record.get("projection", []) or []:
                    for event in step_record.get("events", []) or []:
                        event_type = str(event.get("type", ""))
                        if event_type not in (
                            "projection_error",
                            "conflict_resolver_error",
                            "prediction_error",
                        ):
                            continue
                        event_key = (
                            attempt.get("mode"),
                            cand_record.get("action_id"),
                            step_record.get("step"),
                            event_type,
                            event.get("exception_type"),
                            event.get("message"),
                            event.get("rule"),
                            event.get("reason"),
                        )
                        if event_key in seen_projection_events:
                            continue
                        seen_projection_events.add(event_key)
                        log_discrepancy(
                            "projection_error",
                            "warning",
                            expected={"projection": "success"},
                            actual={
                                "event_type": event_type,
                                "mode": attempt.get("mode"),
                                "action_id": cand_record.get("action_id"),
                                "step": step_record.get("step"),
                                "exception_type": event.get(
                                    "exception_type"
                                ),
                                "message": event.get("message"),
                                "rule": event.get("rule"),
                                "reason": event.get("reason"),
                            },
                            context={
                                "state_hash": before_hash,
                                "mode": attempt.get("mode"),
                                "action_id": cand_record.get("action_id"),
                                "step": step_record.get("step"),
                                "event_type": event_type,
                                "world_state_hash": step_record.get(
                                    "world_state_hash", ""
                                ),
                            },
                        )

        # 8. Fail-safe if nothing works.
        if selected is None:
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
            log_discrepancy(
                "fail_safe",
                "critical",
                expected={"selected_action": True},
                actual={
                    "selected": None,
                    "reason": reason,
                    "budget_exhausted": budget_exhausted,
                    "fail_safe": copy.deepcopy(fail_safe_result),
                },
                context={
                    "state_hash": before_hash,
                    "mode": world.mode,
                    "final_mode": final_mode,
                    "modes_tried": list(modes_to_try),
                    "candidate_count": len(final_attempt_candidates),
                },
            )
            hard_conflicts: list[dict[str, Any]] = []
            seen_hard_conflicts: set[tuple[Any, ...]] = set()
            for attempt in mode_attempts:
                for cand_record in attempt.get("candidates", []) or []:
                    for constraint in (
                        cand_record.get("constraints", []) or []
                    ):
                        if not constraint.get("hard"):
                            continue
                        try:
                            violation = float(
                                constraint.get("violation", 0.0) or 0.0
                            )
                        except (TypeError, ValueError):
                            violation = 1.0
                        if violation <= 0.0:
                            continue
                        key = (
                            attempt.get("mode"),
                            cand_record.get("action_id"),
                            constraint.get("id"),
                            constraint.get("detail"),
                        )
                        if key in seen_hard_conflicts:
                            continue
                        seen_hard_conflicts.add(key)
                        hard_conflicts.append(
                            {
                                "mode": attempt.get("mode"),
                                "action_id": cand_record.get("action_id"),
                                "constraint_id": constraint.get("id"),
                                "category": constraint.get("category"),
                                "detail": constraint.get("detail"),
                            }
                        )
            if hard_conflicts:
                log_discrepancy(
                    "constraint_contradiction",
                    "critical",
                    expected={"feasible_candidate": True},
                    actual={
                        "selected": None,
                        "reason": reason,
                        "hard_violations": hard_conflicts,
                    },
                    context={
                        "state_hash": before_hash,
                        "mode": world.mode,
                        "modes_tried": list(modes_to_try),
                    },
                )

        # 9. Build trace.
        elapsed = time.monotonic() - monotonic_start
        elapsed_ms = elapsed * 1000.0

        goal_stack = GoalStack(list(thought_world.goals))
        goal_summary = goal_stack.summary()
        intentions = derive_intentions(
            thought_world, agent_id, profile, self.memory
        )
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
        if selected is not None and constraints_overridden:
            log_discrepancy(
                "constraint_override",
                "info",
                expected={"selected_soft_constraints_satisfied": True},
                actual={
                    "selected": selected.action_id,
                    "constraints_overridden": list(constraints_overridden),
                    "total_violation": round(
                        float(selected.total_violation), 6
                    ),
                    "cost": round(float(selected.cost), 6),
                },
                context={
                    "state_hash": before_hash,
                    "mode": final_mode,
                    "action_id": selected.action_id,
                },
            )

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
            discrepancy_ids=list(
                dict.fromkeys(
                    list(discrepancy_ids) + list(self._induction_discrepancy_ids)
                )
            ),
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
            induction={
                "enabled": self.config.enable_inductive_generalisation,
                "inductions_done": self._inductions_done,
                "max_layers": self.config.max_induction_layers,
                "budget_ms": self.config.induction_budget_ms,
                "elapsed_ms": round(self._induction_elapsed_ms, 3),
                "budget_exhausted": (
                    self.config.induction_budget_ms is not None
                    and self._induction_elapsed_ms
                    >= float(self.config.induction_budget_ms)
                ),
                "records": list(self._induction_records),
                "discrepancy_ids": list(self._induction_discrepancy_ids),
            },
            deductions={
                "enabled": self.config.enable_thought_deductions,
                "max_passes": self.config.max_deduction_passes,
                "max_layers": self.config.max_deduction_layers,
                "max_bindings": self.config.max_deduction_bindings,
                "bindings_truncated": self._deduction_bindings_truncated,
                "deductions_count": len(self._deduction_records),
                "effects_applied": sum(
                    1
                    for rec in self._deduction_records
                    if rec.get("effect_applied")
                ),
                "records": list(self._deduction_records),
                "auto_composed": list(self._auto_composed_records),
            },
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

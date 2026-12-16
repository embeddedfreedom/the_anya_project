"""Block 4: Thought Engine (minimal vertical slice).

One decision cycle over a single at-risk object:

  1. find an at-risk object
  2. generate candidate actions
  3. project each candidate onto a Thought Copy
  4. evaluate hard/soft constraints on the copy
  5. select the best feasible candidate, or abandon to the next mode
  6. invoke the domain fail-safe if no mode works

Not yet implemented: working memory, associative chaining, N-step
multi-agent projection, policy prediction, think-time budget, confidence
propagation, and the full DecisionTrace schema (Sections 8 and 22).
"""

import hashlib
from typing import Any, Protocol

from core.copy import WorldState, copy_world


class DomainProfile(Protocol):
    """Subset of the DomainProfile contract used by the sanity engine."""

    name: str
    state_space: str
    time_kind: str
    modes: dict[str, Any]
    constraint_precedence: list[str]
    fail_safe: str

    def make_book(self) -> Any: ...

    def find_at_risk(self, world: WorldState) -> str | None: ...

    def generate_candidates(
        self, world: WorldState, object_id: str
    ) -> list[dict[str, Any]]: ...

    def fallback_modes(self, current_mode: str) -> list[str]: ...

    def evaluate_candidate(
        self, projected: WorldState, candidate: dict[str, Any], mode: str
    ) -> dict[str, Any]: ...

    def apply_candidate(self, world: WorldState, candidate: dict[str, Any]) -> None: ...

    def invoke_fail_safe(self, world: WorldState) -> dict[str, Any]: ...


def fingerprint(world: WorldState) -> str:
    """Deterministic state hash for the sanity slice."""
    return hashlib.sha256(repr(world).encode("utf-8")).hexdigest()


def project(
    world: WorldState, candidate: dict[str, Any], profile: DomainProfile
) -> WorldState:
    """Apply a candidate to a Thought Copy. The original is untouched."""
    projected = copy_world(world)
    profile.apply_candidate(projected, candidate)
    return projected


def decide(
    world: WorldState, profile: DomainProfile, trace_id: str = "trace_0"
) -> dict[str, Any]:
    """Run one decision cycle and return its trace."""
    before = fingerprint(world)
    at_risk = profile.find_at_risk(world)

    goal_text = "none"
    if world.goals:
        first = world.goals[0]
        goal_text = (
            first.description if hasattr(first, "description") else str(first)
        )

    trace: dict[str, Any] = {
        "trace_id": trace_id,
        "domain": world.domain,
        "mode": world.mode,
        "at_risk_object": at_risk or "none",
        "goal": goal_text,
        "modes_tried": [],
        "final_mode": world.mode,
        "original_untouched": False,
    }

    if at_risk is None:
        trace["reason"] = "no object is at risk"
        trace["original_untouched"] = fingerprint(world) == before
        return trace

    candidates = profile.generate_candidates(world, at_risk)

    for mode in profile.fallback_modes(world.mode):
        results: list[dict[str, Any]] = []
        for candidate in candidates:
            projected = project(world, candidate, profile)
            evaluation = profile.evaluate_candidate(projected, candidate, mode)
            results.append({**candidate, **evaluation})

        trace["modes_tried"].append({"mode": mode, "candidates": results})
        feasible = [result for result in results if result["feasible"]]
        if feasible:
            feasible.sort(key=lambda result: (result["soft_score"], result["action_id"]))
            selected = feasible[0]
            trace["selected"] = selected
            trace["final_mode"] = mode
            if mode != world.mode:
                trace["abandoned"] = mode
            trace["reason"] = (
                f"lowest soft penalty ({selected['soft_score']}) "
                f"among {len(feasible)} feasible candidate(s) in {mode} mode"
            )
            trace["original_untouched"] = fingerprint(world) == before
            return trace

    trace["final_mode"] = world.mode
    trace["fail_safe"] = profile.invoke_fail_safe(world)
    trace["reason"] = "no feasible candidate in any mode; fail-safe holds"
    trace["original_untouched"] = fingerprint(world) == before
    return trace

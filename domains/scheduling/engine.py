"""Scheduling domain decision cycle (single-at-risk-object sanity slice).

Previously lived inside core/engine.py; moved here so the core blocks stay
strictly domain-neutral. The generic ThoughtEngine remains in core/engine.py.
"""

from typing import Any

from core.copy import WorldState, copy_world
from core.signature import state_hash


def fingerprint(world: WorldState) -> str:
    """Deterministic state hash for the sanity slice."""
    return state_hash(world, None)  # type: ignore[arg-type]


def decide(
    world: WorldState,
    profile: Any,
    trace_id: str = "trace_0",
) -> dict[str, Any]:
    """Backward-compatible single-at-risk-object decision cycle."""
    before = state_hash(world, None)  # type: ignore[arg-type]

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
        trace["original_untouched"] = state_hash(world, None) == before  # type: ignore[arg-type]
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
            trace["original_untouched"] = state_hash(world, None) == before  # type: ignore[arg-type]
            return trace

    trace["final_mode"] = world.mode
    trace["fail_safe"] = profile.invoke_fail_safe(world)
    trace["reason"] = "no feasible candidate in any mode; fail-safe holds"
    trace["original_untouched"] = state_hash(world, None) == before  # type: ignore[arg-type]
    return trace

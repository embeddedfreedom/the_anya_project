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
"""DecisionTrace rendering (minimal sanity renderer).

Renders the generic ``core.engine.DecisionTrace`` dict structure (Section
8.13).  Structured persistence to ``traces.jsonl`` lives in
``core.persistence.append_trace``.
"""

from typing import Any


def candidate_action(candidate: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the domain-facing action dict from a trace candidate record."""
    action: dict[str, Any] = {
        "action_id": candidate.get("action_id", ""),
        "action": candidate.get("schema", ""),
        "agent_id": candidate.get("agent_id", ""),
    }
    parameters = candidate.get("parameters")
    if isinstance(parameters, dict):
        action.update(parameters)
    return action


def format_candidate(candidate: dict[str, Any]) -> str:
    status = "FEASIBLE" if candidate.get("feasible") else "REJECTED"
    reasons: list[str] = []
    if candidate.get("rejection_reason"):
        reasons.append(str(candidate["rejection_reason"]))
    elif isinstance(candidate.get("constraints"), list):
        for record in candidate["constraints"]:
            if not isinstance(record, dict):
                continue
            if float(record.get("violation", 0.0) or 0.0) <= 0.0:
                continue
            detail = record.get("detail") or record.get("id") or "violated"
            prefix = "soft" if not record.get("hard", True) else "hard"
            reasons.append(f"{prefix}: {detail}")
    # Legacy candidate keys (kept for backwards-compatible rendering).
    if not reasons:
        reasons.extend(str(v) for v in candidate.get("hard_violations", []) or [])
        reasons.extend(
            f"soft: {v}" for v in candidate.get("soft_violations", []) or []
        )
    reason_text = "; ".join(reasons) if reasons else "ok"
    cost = candidate.get("cost")
    cost_text = f" cost={cost:.3f}" if isinstance(cost, (int, float)) else ""
    return f"  {candidate.get('action_id', ''):<34} {status:<9} {reason_text}{cost_text}"


def _candidate_attempts(trace: dict[str, Any]) -> list[dict[str, Any]]:
    attempts = trace.get("mode_attempts")
    if isinstance(attempts, list) and attempts:
        return [a for a in attempts if isinstance(a, dict)]
    legacy = trace.get("modes_tried")
    if isinstance(legacy, list):
        return [a for a in legacy if isinstance(a, dict)]
    return [{"mode": trace.get("mode", ""), "candidates": trace.get("candidates", [])}]


def print_trace(trace: dict[str, Any]) -> None:
    print("=" * 78)
    print(
        f"DecisionTrace {trace.get('trace_id', '')}  "
        f"domain={trace.get('domain', '')}  "
        f"mode={trace.get('mode', '')}"
    )
    print("=" * 78)
    goals = trace.get("goal_summary")
    if isinstance(goals, list):
        goal_text = "; ".join(str(g) for g in goals) if goals else "none"
    else:
        goal_text = str(trace.get("goal") or "none")
    print(f"Goal: {goal_text}")
    working = trace.get("working_memory")
    if isinstance(working, list) and working:
        print(f"Working memory ({len(working)}): {', '.join(map(str, working))}")
    chain = trace.get("activation_chain")
    if isinstance(chain, list) and chain:
        print(f"Activation chain links: {len(chain)}")
    print(f"Snapshot: {trace.get('snapshot_id', '')}")
    print(f"Unknown policy: {trace.get('unknown_policy_applied')}")
    print()

    attempts = _candidate_attempts(trace)
    for index, entry in enumerate(attempts):
        mode = entry.get("mode", "")
        if index > 0:
            previous_mode = attempts[index - 1].get("mode", "")
            print(
                f"No feasible candidate in {previous_mode} mode -> "
                f"abandon to {mode}"
            )
            print()
        print(f"Candidates in {mode} mode:")
        for candidate in entry.get("candidates", []) or []:
            if isinstance(candidate, dict):
                print(format_candidate(candidate))
        print()

    selected = trace.get("selected")
    if isinstance(selected, dict):
        selected_id = selected.get("action_id", "")
    else:
        selected_id = selected
    if selected_id:
        print(f"SELECTED: {selected_id}  (mode={trace.get('final_mode', trace.get('mode', ''))})")
        print(f"  reason: {trace.get('reason', '')}")
    else:
        fail_safe = trace.get("fail_safe") or {}
        if isinstance(fail_safe, dict):
            detail = fail_safe.get("message") or fail_safe.get("result") or fail_safe
        else:
            detail = fail_safe
        print(f"FAIL-SAFE: {detail}")

    budget = trace.get("budget")
    if isinstance(budget, dict):
        print(
            f"Budget: projections={budget.get('projections')} "
            f"elapsed_ms={budget.get('elapsed_ms')} "
            f"exhausted={budget.get('exhausted', budget.get('budget_exhausted'))}"
        )
    if "original_untouched" in trace:
        print(
            "Original world untouched during projection: "
            f"{trace['original_untouched']}"
        )
    print(f"Final mode: {trace.get('final_mode', trace.get('mode', ''))}")
    print("=" * 78)

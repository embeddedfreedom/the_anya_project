"""DecisionTrace rendering (minimal sanity renderer).

Full structured DecisionTrace persistence to ``traces.jsonl`` is a later phase
(Section 8.13).
"""

from typing import Any


def format_candidate(candidate: dict[str, Any]) -> str:
    status = "FEASIBLE" if candidate["feasible"] else "REJECTED"
    reasons = list(candidate["hard_violations"])
    reasons.extend(f"soft: {violation}" for violation in candidate["soft_violations"])
    reason_text = "; ".join(reasons) if reasons else "ok"
    return f"  {candidate['action_id']:<34} {status:<9} {reason_text}"


def print_trace(trace: dict[str, Any]) -> None:
    print("=" * 78)
    print(
        f"DecisionTrace {trace['trace_id']}  "
        f"domain={trace['domain']}  mode={trace['mode']}"
    )
    print("=" * 78)
    print(f"At-risk object: {trace['at_risk_object']}")
    print(f"Goal: {trace['goal']}")
    print()

    modes_tried = trace.get("modes_tried", [])
    for index, entry in enumerate(modes_tried):
        if index > 0:
            previous_mode = modes_tried[index - 1]["mode"]
            print(
                f"No feasible candidate in {previous_mode} mode -> "
                f"abandon to {entry['mode']}"
            )
            print()
        print(f"Candidates in {entry['mode']} mode:")
        for candidate in entry["candidates"]:
            print(format_candidate(candidate))
        print()

    if trace.get("selected"):
        selected = trace["selected"]
        print(f"SELECTED: {selected['action_id']}  (mode={trace['final_mode']})")
        print(f"  reason: {trace['reason']}")
    else:
        fail_safe = trace.get("fail_safe")
        if isinstance(fail_safe, dict):
            fail_safe = fail_safe.get("message", fail_safe)
        print(f"FAIL-SAFE: {fail_safe}")

    print()
    print(f"Original world untouched during projection: {trace['original_untouched']}")
    print(f"Final mode: {trace['final_mode']}")
    print("=" * 78)

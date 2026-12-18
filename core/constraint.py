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
"""Block 4: Constraints (Section 14).

A constraint is a deterministic predicate returning a violation in [0, 1].
Hard violations filter candidates; soft violations contribute to the
normalized weighted violation.  Precedence is applied by filtering hard
constraints before goals and soft penalties (Sections 14.3 and 14.5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Universal hardening bounds.
MAX_CONSTRAINT_RECORDS = 10000
MAX_PRECEDENCE_CATEGORIES = 256


@dataclass
class Constraint:
    id: str
    category: str  # domain-defined; physical profile: physical | contextual | personal
    scope: str = "global"  # object | route | action | global
    predicate: Any = None
    weight: float = 1.0
    hard: bool = True
    enabled: bool = True
    source: str = "domain"  # human | learned | context_feed | domain
    description: str = ""
    applies_to: list[str] = field(default_factory=list)
    created_at: float = 0.0
    version: int = 1


def constraint_is_enabled(constraint: Any) -> bool:
    if isinstance(constraint, dict):
        return bool(constraint.get("enabled", True))
    return bool(getattr(constraint, "enabled", True))


def constraint_applies(constraint: Any, candidate: dict[str, Any], mode: str) -> bool:
    """Check optional ``applies_to`` filter (classes, agents, modes, tags)."""
    applies_to = (
        constraint.get("applies_to", []) if isinstance(constraint, dict)
        else getattr(constraint, "applies_to", [])
    )
    if not applies_to:
        return True
    values = set()
    for key in (
        "mode", "agent_id", "class_name", "class_type", "schema", "action",
        "job_id", "vehicle_id", "piece_id", "object_id", "tag",
    ):
        value = candidate.get(key)
        if value is not None:
            values.add(str(value))
    if candidate.get("tags"):
        values.update(str(tag) for tag in candidate["tags"])
    if candidate.get("object"):
        values.add(str(candidate["object"]))
    # A constraint applies when any listed target matches the candidate/mode.
    return bool(values.intersection(str(item) for item in applies_to))


def resolve_violation(raw: Any) -> tuple[float, str]:
    """Normalize predicate result to ``(violation, detail)``.

    Accepted shapes: float/int in [0, 1], bool (True means satisfied -> 0.0,
    False -> 1.0), ``(violation, detail)``, or dict with ``violation``.
    """
    detail = ""
    if isinstance(raw, dict):
        violation = raw.get("violation", raw.get("score", 0.0))
        detail = str(raw.get("detail", raw.get("reason", "")))
    elif isinstance(raw, (tuple, list)):
        if not raw:
            return 0.0, ""
        violation = raw[0]
        if len(raw) > 1 and raw[1] is not None:
            detail = str(raw[1])
    elif isinstance(raw, bool):
        return (0.0 if raw else 1.0), ("satisfied" if raw else "violated")
    else:
        violation = raw
    try:
        number = float(violation)
    except (TypeError, ValueError):
        return 1.0, detail or f"invalid violation value {violation!r}"
    if number != number:  # NaN
        number = 1.0
    return max(0.0, min(1.0, number)), detail


def evaluate_constraint(
    constraint: Any,
    projected_world: Any,
    candidate: dict[str, Any],
    mode: str,
    profile: Any = None,
) -> dict[str, Any]:
    """Evaluate one constraint and return its trace record.

    Predicate receives ``(projected_world, candidate)`` and may return a
    violation float/bool, a ``(violation, detail)`` tuple, or a dict.
    Exceptions make the constraint a hard failure with the error recorded.
    """
    cid = (
        constraint.get("id", "") if isinstance(constraint, dict)
        else getattr(constraint, "id", "")
    )
    category = (
        constraint.get("category", "") if isinstance(constraint, dict)
        else getattr(constraint, "category", "")
    )
    weight = float(
        constraint.get("weight", 1.0) if isinstance(constraint, dict)
        else getattr(constraint, "weight", 1.0)
    )
    # Hardening: clamp weight to non-negative finite range.
    if weight != weight:  # NaN
        weight = 1.0
    weight = max(0.0, min(weight, 1e6))
    default_hard = bool(
        constraint.get("hard", True) if isinstance(constraint, dict)
        else getattr(constraint, "hard", True)
    )
    hard = default_hard
    hard_hook = getattr(profile, "constraint_is_hard", None) if profile else None
    if callable(hard_hook):
        try:
            hard = bool(hard_hook(constraint, mode))
        except Exception:
            hard = default_hard
    predicate = (
        constraint.get("predicate") if isinstance(constraint, dict)
        else getattr(constraint, "predicate", None)
    )
    violation = 0.0
    detail = ""
    error: str | None = None
    if callable(predicate):
        try:
            raw = predicate(projected_world, candidate)
            violation, detail = resolve_violation(raw)
        except Exception as exc:  # predicate errors surface as violations
            violation = 1.0
            error = f"{type(exc).__name__}: {exc}"
            detail = f"constraint evaluation failed: {error}"
    # Hardening: clamp violation to [0,1].
    if violation != violation:  # NaN
        violation = 1.0
    violation = max(0.0, min(1.0, violation))
    record: dict[str, Any] = {
        "id": cid,
        "category": category,
        "hard": hard,
        "weight": weight,
        "violation": violation,
        "contribution": weight * violation,
        "detail": detail,
        "source": "predicate",
    }
    if error:
        record["error"] = error
    return record


def aggregate_violations(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute raw and normalized weighted violation (Section 14.4)."""
    # Hardening: cap records processed to prevent O(n) blowup.
    records = records[:MAX_CONSTRAINT_RECORDS]
    raw = 0.0
    weight_total = 0.0
    for record in records:
        weight = float(record.get("weight", 1.0)) or 0.0
        violation = float(record.get("violation", 0.0)) or 0.0
        if weight != weight:  # NaN
            weight = 0.0
        if violation != violation:  # NaN
            violation = 1.0
        raw += weight * violation
        weight_total += abs(weight)
    normalized = raw / weight_total if weight_total > 0.0 else 0.0
    return {
        "raw_violation": raw,
        "total_violation": max(0.0, min(1.0, normalized)),
        "weight_total": weight_total,
    }


def precedence_order(
    constraints: list[Any],
    precedence: list[str] | None = None,
) -> list[Any]:
    """Order constraints with hard ones first, then category precedence."""
    order = list(precedence or ["physical", "contextual", "personal"])
    # Hardening: cap precedence categories.
    if len(order) > MAX_PRECEDENCE_CATEGORIES:
        order = order[:MAX_PRECEDENCE_CATEGORIES]

    def key(item: tuple[int, Any]) -> tuple:
        index, constraint = item
        category = (
            constraint.get("category", "") if isinstance(constraint, dict)
            else getattr(constraint, "category", "")
        )
        hard = (
            bool(constraint.get("hard", True)) if isinstance(constraint, dict)
            else bool(getattr(constraint, "hard", True))
        )
        cat_rank = order.index(category) if category in order else len(order)
        return (0 if hard else 1, cat_rank, index)

    return [c for _, c in sorted(enumerate(constraints), key=key)]


def constraint_version_entry(constraint: Any, change_type: str, summary: str, author: str) -> dict[str, Any]:
    """Create a version entry for an edited constraint (Section 14.6)."""
    return {
        "id": getattr(constraint, "id", constraint.get("id", "") if isinstance(constraint, dict) else ""),
        "version": getattr(constraint, "version", 1),
        "change_type": change_type,
        "summary": summary,
        "author": author,
    }

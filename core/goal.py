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
"""Block 4: Goals and goal stack (Section 13).

The stack is derived each decision from ``WorldState.goals``.  Goals rank
feasible candidates and drive mode/trace summaries; they never override a
hard constraint (Section 13.6).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

# Universal hardening bounds.
MAX_GOALS = 1024
MAX_DECOMPOSITION_DEPTH = 32


@dataclass
class Goal:
    id: str
    description: str
    predicate: Any = None
    priority: float = 0.0
    deadline: float | None = None
    parent_goal: str | None = None
    mode: str = ""
    status: str = "active"  # active | satisfied | abandoned | failed
    created_by: str = "domain"  # human | context | engine
    created_at: float = 0.0
    success_condition: str = ""
    failure_condition: str | None = None


def goal_sort_key(goal: Goal) -> tuple:
    """Section 13.3 deterministic ordering (higher priority first)."""
    return (
        -float(getattr(goal, "priority", 0.0)),
        getattr(goal, "deadline", None) is None,
        float(getattr(goal, "deadline", 0.0) or 0.0),
        float(getattr(goal, "created_at", 0.0) or 0.0),
        str(getattr(goal, "id", "")),
    )


class GoalStack:
    """Ordered active goals with lifecycle and conflict helpers."""

    def __init__(self, goals: Iterable[Any] | None = None) -> None:
        self.goals: list[Any] = list(goals or [])

    def active(self) -> list[Any]:
        return sorted(
            (g for g in self.goals if getattr(g, "status", "active") == "active"),
            key=goal_sort_key,
        )

    def top(self) -> Any | None:
        active = self.active()
        return active[0] if active else None

    def summary(self) -> list[str]:
        return [getattr(g, "description", str(g)) for g in self.active()]

    def push(self, goal: Any) -> None:
        """Add a goal or update an existing one with the same id."""
        # Hardening: cap total goals.
        if len(self.goals) >= MAX_GOALS:
            return
        gid = getattr(goal, "id", None)
        for index, existing in enumerate(self.goals):
            if gid is not None and getattr(existing, "id", None) == gid:
                self.goals[index] = goal
                return
        self.goals.append(goal)

    def decompose(
        self,
        parent_id: str,
        children: Iterable[Any],
        mode: str | None = None,
        _depth: int = 0,
    ) -> list[Any]:
        """Attach child goals inheriting priority and mode (Section 13.2)."""
        # Hardening: bound decomposition depth to prevent runaway recursion.
        if _depth >= MAX_DECOMPOSITION_DEPTH:
            return []
        parent = next(
            (g for g in self.goals if getattr(g, "id", None) == parent_id),
            None,
        )
        created: list[Any] = []
        for child in children:
            if len(self.goals) >= MAX_GOALS:
                break
            if parent is not None:
                child.parent_goal = parent_id
                child.priority = getattr(parent, "priority", child.priority)
                if mode is not None:
                    child.mode = mode
                elif not getattr(child, "mode", ""):
                    child.mode = getattr(parent, "mode", "")
            self.push(child)
            created.append(child)
            # Recursively decompose children if they have their own children.
            child_children = getattr(child, "_children", None) or []
            if child_children:
                created.extend(
                    self.decompose(getattr(child, "id", ""), child_children, mode, _depth + 1)
                )
        return created

    def mark(self, goal_id: str, status: str) -> Any | None:
        for goal in self.goals:
            if getattr(goal, "id", None) == goal_id:
                goal.status = status
                return goal
        return None

    def evaluate_predicates(self, world: Any) -> list[Any]:
        """Mark goals whose callable predicate is already satisfied."""
        changed: list[Any] = []
        for goal in self.active():
            predicate = getattr(goal, "predicate", None)
            if callable(predicate):
                try:
                    satisfied = bool(predicate(world))
                except Exception:
                    satisfied = False
                if satisfied:
                    goal.status = "satisfied"
                    changed.append(goal)
        return changed

    def resolve_conflicts(self) -> dict[str, Any]:
        """Return the winning top goal and any equal-rank conflict flag.

        Full semantic conflict detection (''satisfying one makes the other's
        predicate false'') requires domain predicates; the deterministic
        ordering and surfacing rule from Section 13.4 are implemented here.
        """
        active = self.active()
        if not active:
            return {"top": None, "conflict": False, "tied": []}
        top = active[0]
        tied = [
            g
            for g in active[1:]
            if goal_sort_key(g)[:4] == goal_sort_key(top)[:4]
        ]
        return {"top": top, "conflict": bool(tied), "tied": tied}

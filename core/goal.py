"""Goal record (Section 13.1).

GoalStack ordering, decomposition, conflict resolution, and lifecycle are later
phases.
"""

from dataclasses import dataclass
from typing import Any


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

"""Constraint record (Section 14.1).

Constraint evaluation is domain-supplied in the current sanity slice; weighted
precedence and contradiction handling are later phases.
"""

from dataclasses import dataclass, field
from typing import Any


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

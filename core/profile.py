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
"""Domain-neutral DomainProfile contract (Section 4.1).

Every domain supplies one of these. The five core blocks read only these
fields and hooks; they never import a domain module.
"""

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable

# Section 10.1: the portable core vocabulary. Domains may register custom
# primitives in ``DomainProfile.configuration`` and validate them themselves.
CANONICAL_PRIMITIVES = frozenset(
    {
        "move",
        "rotate",
        "scale",
        "stop",
        "attach",
        "detach",
        "insert",
        "mode_switch",
    }
)

# Universal hardening bounds.
MAX_ACTION_SCHEMAS = 4096
MAX_CONFLICT_RULES = 4096
MAX_CONSTRAINTS = 4096
MAX_SIGNATURE_CHANNELS = 256
MAX_CONFIG_KEYS = 1024
MAX_RELATION_VOCAB = 4096

Predicate = Callable[[Any, dict[str, Any]], tuple[bool, str]]
Effect = Callable[[Any], None]


@dataclass(frozen=True)
class SignatureChannel:
    """A named fixed-length vector channel (Section 11)."""

    name: str
    length: int
    extractor: Callable[..., Any] | None = None
    metric: str = "weighted_l2"
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("signature channel name must be non-empty")
        if self.length <= 0:
            raise ValueError("signature channel length must be positive")
        if self.weight < 0.0:
            raise ValueError("signature channel weight must be non-negative")


@dataclass
class ActionSchema:
    """Action schema record (Section 10.3)."""

    name: str
    primitive: str
    parameters: dict[str, Any] = field(default_factory=dict)
    preconditions: list[Predicate] = field(default_factory=list)
    effects: list[Effect] = field(default_factory=list)
    cost_spec: dict[str, Any] = field(default_factory=dict)
    supported_domains: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("action schema name must be non-empty")
        if not self.primitive:
            raise ValueError("action schema primitive must be non-empty")


def validate_action_schema(
    schema: ActionSchema, supported_primitives: set[str] | frozenset[str] | None = None
) -> None:
    """Reject unsupported primitives at schema validation (Sections 10.1, 10.5)."""
    if schema.primitive not in CANONICAL_PRIMITIVES:
        custom = schema.primitive.startswith("custom:")
        if not custom:
            raise ValueError(
                f"unknown primitive {schema.primitive!r}; custom primitives use "
                "the 'custom:' prefix"
            )
    if supported_primitives is not None and schema.primitive not in supported_primitives:
        raise ValueError(
            f"primitive {schema.primitive!r} is not supported by this profile"
        )


@dataclass
class ConflictRule:
    """Domain-registered conflict rule descriptor (Section 7.4)."""

    name: str
    predicate: Any = None
    description: str = ""


def canonicalize_value(value: Any) -> Any:
    """Return a deterministic JSON-compatible representation of ``value``."""
    if isinstance(value, dict):
        return {
            str(key): canonicalize_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [canonicalize_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [canonicalize_value(item) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, default=str))
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        if value == 0.0:
            return 0.0
    if isinstance(value, bytes):
        return value.hex()
    return value


_canonicalize = canonicalize_value


@dataclass
class DomainProfile:
    """The single extension point for a domain (Section 4.1)."""

    name: str
    state_schema: dict[str, Any]
    state_space: str  # metric | grid | graph | symbolic | custom ...
    time_kind: str  # continuous | discrete | event

    signature_channels: dict[str, SignatureChannel] = field(default_factory=dict)
    relation_vocabulary: dict[str, Any] = field(default_factory=dict)
    action_schemas: list[ActionSchema] = field(default_factory=list)
    conflict_rules: list[Any] = field(default_factory=list)
    policy_features: dict[str, Any] = field(default_factory=dict)
    teacher_predicates: dict[str, Any] = field(default_factory=dict)
    modes: dict[str, Any] = field(default_factory=dict)
    constraints: list[Any] = field(default_factory=list)
    constraint_precedence: list[str] = field(
        default_factory=lambda: ["physical", "contextual", "personal"]
    )
    fail_safe: str = ""
    configuration: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Hardening: validate collection sizes.
        if not self.name:
            raise ValueError("DomainProfile.name must be non-empty")
        if len(self.action_schemas) > MAX_ACTION_SCHEMAS:
            raise ValueError(
                f"action_schemas exceeds {MAX_ACTION_SCHEMAS} entries"
            )
        if len(self.conflict_rules) > MAX_CONFLICT_RULES:
            raise ValueError(
                f"conflict_rules exceeds {MAX_CONFLICT_RULES} entries"
            )
        if len(self.constraints) > MAX_CONSTRAINTS:
            raise ValueError(
                f"constraints exceeds {MAX_CONSTRAINTS} entries"
            )
        if len(self.signature_channels) > MAX_SIGNATURE_CHANNELS:
            raise ValueError(
                f"signature_channels exceeds {MAX_SIGNATURE_CHANNELS} entries"
            )
        if len(self.configuration) > MAX_CONFIG_KEYS:
            raise ValueError(
                f"configuration exceeds {MAX_CONFIG_KEYS} keys"
            )
        if len(self.relation_vocabulary) > MAX_RELATION_VOCAB:
            raise ValueError(
                f"relation_vocabulary exceeds {MAX_RELATION_VOCAB} entries"
            )

    def canonical_state(self, state: dict[str, Any]) -> Any:
        """Return the canonical JSON-compatible representation of ``domain_state``."""
        canonicalizer = self.state_schema.get("canonicalizer")
        if callable(canonicalizer):
            return canonicalize_value(canonicalizer(state))
        data: dict[str, Any] = dict(state)
        fields = self.state_schema.get("fields")
        if fields is not None:
            data = {key: data[key] for key in fields if key in data}
        exclude = self.state_schema.get("exclude") or []
        for key in exclude:
            data.pop(key, None)
        return canonicalize_value(data)

    # Optional domain hooks (default no-ops; domains override as needed).

    def active_agent_ids(self, world: Any) -> list[str]:
        """Agent ids that act on the next projection step.

        Turn-based domains return the side to move; simultaneous domains
        (e.g. multi-agent physical profiles) return all acting agents.
        """
        return []

    def predict_agent_action(
        self, world: Any, agent_id: str
    ) -> dict[str, Any] | None:
        """Deterministic next action for a non-ego agent during projection."""
        return None

    def is_terminal(self, world: Any) -> bool:
        """True when the projected state has ended (win, draw, terminal)."""
        return False

    def constraint_is_hard(self, constraint: Any, mode: str) -> bool:
        """Whether ``constraint`` is hard in ``mode`` (default: constraint flag)."""
        if isinstance(constraint, dict):
            return bool(constraint.get("hard", True))
        return bool(getattr(constraint, "hard", True))

    def conflict_is_hard(self, conflict_event: Any, mode: str) -> bool:
        """Whether a detected conflict event rejects a candidate in ``mode``."""
        severity = (
            conflict_event.get("severity", "hard")
            if isinstance(conflict_event, dict)
            else getattr(conflict_event, "severity", "hard")
        )
        return severity == "hard"

    def goal_deadline_exceeded(
        self, goal: Any, candidate: dict[str, Any]
    ) -> bool:
        """True if ``candidate`` parameters would exceed ``goal``'s deadline."""
        return False

    def apply_context_fact(self, world: Any, fact: dict[str, Any]) -> bool:
        """Apply a live context fact to a Thought Copy.

        Returns True when the fact changed the world.  Domain profiles that
        consume external context facts override this hook; the default is a
        no-op so the fact is still traced.
        """
        return False

    def invoke_context_fact(self, world: Any, fact: dict[str, Any]) -> bool:
        """Alias for :meth:`apply_context_fact` used by the engine."""
        return self.apply_context_fact(world, fact)

    def derive_relations(self, world: Any) -> int:
        """Recompute spatiotemporal relations on a Thought Copy.

        Domains override this hook to derive relations (e.g. ``approaches``,
        ``hits``, ``blocks``) from current positions, velocities, and geometry
        before deductions are evaluated.  Returns the number of relations
        added or updated; the default is a no-op returning 0.
        """
        return 0

    def apply_deduction_effect(
        self, world: Any, deduction: dict[str, Any]
    ) -> bool:
        """Apply an active (human-promoted) deduction's effect to a Thought Copy.

        Called only for ``status == "active"`` concepts inside a Thought Copy
        so deductions can interact back with the spatiotemporal world (e.g.
        halting a rigid body on ``COLLISION`` or recording a derived relation
        that enables further deductions).  Provisional concepts are never
        passed here.  Returns ``True`` when the world changed.
        """
        return False

"""Block 3: derived relations (Section 7.3).

Relations are recomputed from current state every tick and projection step.
They are derived state, never stored authority.

The core owns the derivation contract and the domain-neutral built-ins
``same_agent`` and ``attached_to``. Geometry-dependent core names
(``contains``, ``overlaps``, ``connected``, ``supports``, ``blocks``) and any
additional relations are supplied by the profile through
``DomainProfile.relation_vocabulary`` as predicates ``(world, a, b) -> bool``.
"""

from __future__ import annotations

from typing import Any

from core.copy import WorldState
from core.profile import DomainProfile

CORE_RELATION_NAMES = frozenset(
    {
        "contains",
        "overlaps",
        "connected",
        "supports",
        "blocks",
        "same_agent",
        "attached_to",
    }
)


def _same_agent(world: WorldState, a: Any, b: Any) -> bool:
    return a.agent_id is not None and a.agent_id == b.agent_id


def _attached_to(world: WorldState, a: Any, b: Any) -> bool:
    for attachment in world.attachments.values():
        if isinstance(attachment, dict):
            object_a = attachment.get("object_a")
            object_b = attachment.get("object_b")
        else:
            object_a = getattr(attachment, "object_a", None)
            object_b = getattr(attachment, "object_b", None)
        if (object_a == a.id and object_b == b.id) or (
            object_a == b.id and object_b == a.id
        ):
            return True
    return False


CORE_RELATIONS = {
    "same_agent": _same_agent,
    "attached_to": _attached_to,
}


def derive_relations(
    world: WorldState, profile: DomainProfile | None = None
) -> dict[str, dict[str, list[str]]]:
    """Compute derived relations and refresh ``object.relations``.

    Returns ``{object_id: {relation_name: [target_id, ...]}}`` with every list
    deterministically sorted. Profile predicates extend (or override) the core
    built-ins.
    """
    objects = sorted(world.objects.values(), key=lambda obj: obj.id)
    vocabulary: dict[str, Any] = dict(CORE_RELATIONS)
    if profile is not None:
        vocabulary.update(profile.relation_vocabulary)

    relations: dict[str, dict[str, list[str]]] = {}
    for name in sorted(vocabulary):
        predicate = vocabulary[name]
        for a in objects:
            entry = relations.setdefault(a.id, {})
            targets = sorted(
                b.id
                for b in objects
                if a.id != b.id and predicate(world, a, b)
            )
            entry[name] = targets

    for obj in objects:
        obj.relations = relations.setdefault(obj.id, {})
    return relations

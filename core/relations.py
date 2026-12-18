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

# Universal hardening bounds.
MAX_RELATION_VOCAB = 4096
MAX_OBJECTS_FOR_RELATION_DERIVATION = 50000
MAX_RELATION_TARGETS = 4096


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
    # Hardening: cap object count for relation derivation.
    if len(objects) > MAX_OBJECTS_FOR_RELATION_DERIVATION:
        objects = objects[:MAX_OBJECTS_FOR_RELATION_DERIVATION]
    vocabulary: dict[str, Any] = dict(CORE_RELATIONS)
    if profile is not None:
        profile_vocab = profile.relation_vocabulary
        if len(profile_vocab) > MAX_RELATION_VOCAB:
            profile_vocab = dict(
                list(profile_vocab.items())[:MAX_RELATION_VOCAB]
            )
        vocabulary.update(profile_vocab)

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
            # Hardening: cap relation targets per object per relation.
            if len(targets) > MAX_RELATION_TARGETS:
                targets = targets[:MAX_RELATION_TARGETS]
            entry[name] = targets

    for obj in objects:
        obj.relations = relations.setdefault(obj.id, {})
    return relations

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
"""Phase 1 derived relations tests (Section 7.3)."""

import unittest

from core.copy import WorldState
from core.object import Object
from core.profile import DomainProfile
from core.relations import CORE_RELATION_NAMES, derive_relations


def make_world() -> WorldState:
    return WorldState(
        world_id="w0",
        step=0,
        time_step=1.0,
        domain="test",
        time_model="discrete",
        mode="normal",
        objects={
            "a": Object(
                id="a",
                class_name="token",
                agent_id="ego",
                domain_state={"order": 0},
            ),
            "b": Object(
                id="b",
                class_name="token",
                agent_id="ego",
                domain_state={"order": 1},
            ),
            "c": Object(
                id="c",
                class_name="token",
                agent_id="other",
                domain_state={"order": 2},
            ),
        },
        attachments={
            "att1": {
                "id": "att1",
                "object_a": "a",
                "object_b": "c",
                "rigid": True,
                "created_at": 0.0,
            }
        },
    )


class RelationTests(unittest.TestCase):
    def test_core_relation_names(self) -> None:
        self.assertTrue(
            {
                "contains",
                "overlaps",
                "connected",
                "supports",
                "blocks",
                "same_agent",
            }.issubset(CORE_RELATION_NAMES)
        )

    def test_builtin_relations_and_profile_vocabulary(self) -> None:
        world = make_world()
        profile = DomainProfile(
            name="test",
            state_schema={},
            state_space="symbolic",
            time_kind="discrete",
            relation_vocabulary={
                "before": lambda _world, a, b: a.domain_state["order"]
                < b.domain_state["order"]
            },
        )
        relations = derive_relations(world, profile)
        self.assertEqual(relations["a"]["same_agent"], ["b"])
        self.assertEqual(relations["b"]["same_agent"], ["a"])
        self.assertEqual(relations["c"]["same_agent"], [])
        self.assertEqual(relations["a"]["attached_to"], ["c"])
        self.assertEqual(relations["c"]["attached_to"], ["a"])
        self.assertEqual(relations["a"]["before"], ["b", "c"])
        self.assertEqual(relations["c"]["before"], [])
        self.assertEqual(world.objects["a"].relations, relations["a"])

    def test_relations_are_recomputed_not_stale(self) -> None:
        world = make_world()
        profile = DomainProfile(
            name="test",
            state_schema={},
            state_space="symbolic",
            time_kind="discrete",
            relation_vocabulary={
                "before": lambda _world, a, b: a.domain_state["order"]
                < b.domain_state["order"]
            },
        )
        derive_relations(world, profile)
        world.objects["c"].domain_state["order"] = -1
        relations = derive_relations(world, profile)
        self.assertEqual(relations["c"]["before"], ["a", "b"])
        self.assertEqual(relations["a"]["before"], ["b"])

    def test_without_profile_only_builtins_are_derived(self) -> None:
        world = make_world()
        relations = derive_relations(world)
        self.assertEqual(set(relations["a"]), {"same_agent", "attached_to"})


if __name__ == "__main__":
    unittest.main()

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
"""Tests for automatic provisional concept composition from co-occurring matches."""

from __future__ import annotations

import unittest

from core.book import ObjectBook
from core.engine import EngineConfig, ThoughtEngine
from core.generalize import compose_concepts_from_matches, evaluate_concept_chain
from core.memory import MemorySystem
from core.object import Object
from core.teacher import teach_instance
from domains.av import PROFILE, make_world


def _make_obj(
    oid: str,
    class_name: str,
    *,
    x: float = 0.0,
    y: float = 0.0,
    vx: float = 0.0,
    rigid: bool = True,
    deformable: bool = False,
    affordances: list[str] | None = None,
    relations: dict[str, list[str]] | None = None,
) -> Object:
    return Object(
        id=oid,
        class_name=class_name,
        supertype="rigid_body",
        domain_state={},
        space={"position": (x, y)},
        kinematics={"velocity": (vx, 0.0)},
        material={"rigid": rigid, "deformable": deformable},
        affordances=list(affordances or []),
        relations=dict(relations or {}),
    )


class TestAutoComposition(unittest.TestCase):
    def _teach_collision_and_backed(self) -> tuple[ObjectBook, str, str]:
        book = ObjectBook()
        ball = _make_obj(
            "ball_1", "ball", vx=3.0,
            affordances=["can_move", "can_collide"],
            relations={"hits": ["wall_1"]},
        )
        wall = _make_obj(
            "wall_1", "wall", x=1.0, affordances=["can_block"]
        )
        col = teach_instance(
            {"ball_1": ball, "wall_1": wall}, label="COLLISION",
            book=book, steps=[0, 1, 2],
        )["deduced"]

        guard = _make_obj(
            "guard_1", "guardrail", affordances=["can_block"],
            relations={"backs": ["wall_1"]},
        )
        back = teach_instance(
            {"guard_1": guard, "wall_1": wall}, label="BACKED_BY",
            book=book, steps=[0, 1, 2],
        )["deduced"]
        return book, col.name, back.name

    def test_auto_composes_shared_object_and_evaluates_chain(self) -> None:
        book, col_name, back_name = self._teach_collision_and_backed()
        matches = [
            {
                "concept": col_name,
                "objects": {"obj_1": "truck_1", "obj_2": "pillar_1"},
            },
            {
                "concept": back_name,
                "objects": {"obj_1": "retaining_1", "obj_2": "pillar_1"},
            },
        ]
        proposed = compose_concepts_from_matches(matches, book)
        self.assertEqual(len(proposed), 1)
        rec = proposed[0]
        self.assertEqual(rec["name"], "BACKED_BY_AND_COLLISION")
        self.assertEqual(rec["status"], "provisional")
        self.assertEqual(rec["bases"], [back_name, col_name])

        composed = book.concepts[rec["name"]]
        self.assertEqual(composed.status, "provisional")
        self.assertEqual(composed.layer, "composed")
        self.assertEqual(composed.proposed_by, "auto_composition")
        self.assertEqual(composed.object_slots, 3)

        # Evaluate the auto-composed concept on unseen positive & negative cases.
        truck = _make_obj(
            "truck_1", "truck", vx=10.0,
            affordances=["can_move", "can_collide"],
            relations={"hits": ["pillar_1"]},
        )
        pillar = _make_obj("pillar_1", "pillar", affordances=["can_block"])
        retaining = _make_obj(
            "retaining_1", "retaining_wall", affordances=["can_block"],
            relations={"backs": ["pillar_1"]},
        )
        cone = _make_obj(
            "cone_1", "cone", rigid=False, deformable=True,
            affordances=["can_tip"],
        )

        # Map the auto-assigned global roles back to concrete objects.
        inv = {grole: oid for grole, oid in rec["objects"].items()}
        obj_lookup = {
            "truck_1": truck,
            "pillar_1": pillar,
            "retaining_1": retaining,
            "cone_1": cone,
        }
        pos_bound = {grole: obj_lookup[oid] for grole, oid in inv.items()}
        matched_pos, trace_pos = evaluate_concept_chain(
            composed, pos_bound, book, max_layers=3
        )
        self.assertTrue(matched_pos)
        self.assertIn(col_name, trace_pos)
        self.assertIn(back_name, trace_pos)

        neg_bound = dict(pos_bound)
        for grole, oid in inv.items():
            if oid == "retaining_1":
                neg_bound[grole] = cone
        matched_neg, _ = evaluate_concept_chain(
            composed, neg_bound, book, max_layers=3
        )
        self.assertFalse(matched_neg)

    def test_deduplicates_existing_composition(self) -> None:
        book, col_name, back_name = self._teach_collision_and_backed()
        matches = [
            {"concept": col_name, "objects": {"obj_1": "a", "obj_2": "s"}},
            {"concept": back_name, "objects": {"obj_1": "b", "obj_2": "s"}},
        ]
        first = compose_concepts_from_matches(matches, book)
        second = compose_concepts_from_matches(matches, book)
        # Reversed order with different concrete IDs is still the same pattern.
        third = compose_concepts_from_matches(
            [
                {"concept": back_name, "objects": {"obj_1": "x", "obj_2": "z"}},
                {"concept": col_name, "objects": {"obj_1": "y", "obj_2": "z"}},
            ],
            book,
        )
        self.assertEqual(len(first), 1)
        self.assertEqual(second, [])
        self.assertEqual(third, [])

    def test_skips_disjoint_self_lineage_and_composed(self) -> None:
        book, col_name, back_name = self._teach_collision_and_backed()
        # Disjoint objects: no overlap.
        self.assertEqual(
            compose_concepts_from_matches(
                [
                    {"concept": col_name, "objects": {"obj_1": "a", "obj_2": "b"}},
                    {"concept": back_name, "objects": {"obj_1": "c", "obj_2": "d"}},
                ],
                book,
            ),
            [],
        )
        # Self-pair and lineage pair (COLLISION + COLLISION::L1).
        self.assertEqual(
            compose_concepts_from_matches(
                [
                    {"concept": col_name, "objects": {"obj_1": "a", "obj_2": "b"}},
                    {"concept": col_name, "objects": {"obj_1": "a", "obj_2": "b"}},
                    {"concept": "COLLISION", "objects": {"obj_1": "a", "obj_2": "b"}},
                ],
                book,
            ),
            [],
        )
        # Bounds respected.
        self.assertEqual(
            compose_concepts_from_matches(
                [
                    {"concept": col_name, "objects": {"obj_1": "a", "obj_2": "s"}},
                    {"concept": back_name, "objects": {"obj_1": "b", "obj_2": "s"}},
                ],
                book,
                max_slots=2,
            ),
            [],
        )

    def test_non_committing_proposal_leaves_book_untouched(self) -> None:
        book, col_name, back_name = self._teach_collision_and_backed()
        matches = [
            {"concept": col_name, "objects": {"obj_1": "a", "obj_2": "s"}},
            {"concept": back_name, "objects": {"obj_1": "b", "obj_2": "s"}},
        ]
        before = set(book.concepts)
        first = compose_concepts_from_matches(matches, book, add_to_book=False)
        self.assertEqual(len(first), 1)
        self.assertEqual(set(book.concepts), before)
        self.assertIn("definition", first[0])
        second = compose_concepts_from_matches(
            matches,
            book,
            add_to_book=False,
            existing_proposals=first,
        )
        self.assertEqual(second, [])

    def test_thought_engine_auto_composes_approaches_and_blocks(self) -> None:
        book = ObjectBook()
        car = _make_obj(
            "car_t", "car", x=-8.0, vx=5.0,
            affordances=["can_move", "can_collide"],
            relations={"approaches": ["inter_t"]},
        )
        inter = _make_obj("inter_t", "intersection", x=10.0, affordances=["can_block"])
        ped = _make_obj(
            "ped_t", "pedestrian", x=10.0, y=3.5,
            affordances=["can_move"],
            relations={"blocks": ["inter_t"]},
        )
        teach_instance(
            {"car_t": car, "inter_t": inter}, label="APPROACHES",
            book=book, steps=[0, 1, 2],
        )
        teach_instance(
            {"ped_t": ped, "inter_t": inter}, label="BLOCKS",
            book=book, steps=[0, 1, 2],
        )

        world = make_world(
            vehicles=[{"id": "ego", "position": [-20.0, 0.0], "velocity": [8.0, 0.0]}],
            pedestrians=[{"id": "ped_1", "position": [10.0, 3.5]}],
            traffic_lights=[{"id": "tl_1", "position": [8.0, 0.0], "state": "green"}],
        )
        world.objects["intersection_1"] = _make_obj(
            "intersection_1", "intersection", x=10.0, affordances=["can_block"]
        )

        engine = ThoughtEngine(
            PROFILE,
            MemorySystem(),
            EngineConfig(
                horizon=1,
                enable_thought_deductions=True,
                enable_auto_composition=True,
                max_auto_compositions=4,
            ),
            book=book,
        )
        before_book = set(book.concepts)
        trace = engine.decide(world, PROFILE, trace_id="t_autocomp")

        auto = trace["deductions"]["auto_composed"]
        self.assertEqual(len(auto), 1)
        self.assertEqual(auto[0]["name"], "APPROACHES_AND_BLOCKS")
        self.assertEqual(auto[0]["status"], "provisional")
        # Projection must not mutate the shared ObjectBook: proposals are
        # trace-only until a human explicitly commits them.
        self.assertEqual(set(book.concepts), before_book)
        self.assertNotIn("APPROACHES_AND_BLOCKS", book.concepts)
        self.assertIn("definition", auto[0])
        self.assertEqual(auto[0]["definition"]["status"], "provisional")
        from core.book import Concept

        proposal = Concept(**auto[0]["definition"])
        self.assertEqual(proposal.name, "APPROACHES_AND_BLOCKS")
        # Auto-composed concepts stay provisional and never mutate the Thought Copy.
        self.assertEqual(trace["deductions"]["effects_applied"], 0)


if __name__ == "__main__":
    unittest.main()

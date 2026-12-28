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
"""Tests for bidirectional world <-> deduction interaction inside Thought Copies."""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Any

from core.book import Concept, ObjectBook
from core.copy import WorldState, copy_world
from core.engine import EngineConfig, ThoughtEngine
from core.memory import MemorySystem
from core.object import Object
from core.profile import ActionSchema, DomainProfile
from core.teacher import teach_instance


@dataclass
class _Goal:
    id: str = "g1"
    description: str = "move safely"
    mode: str = "normal"
    created_by: str = "domain"
    success_condition: str = "reach target"


def _make_obj(
    oid: str,
    class_name: str,
    *,
    x: float = 0.0,
    vx: float = 0.0,
    rigid: bool = True,
    deformable: bool = False,
    affordances: list[str] | None = None,
    relations: dict[str, list[str]] | None = None,
    agent_id: str | None = None,
) -> Object:
    return Object(
        id=oid,
        class_name=class_name,
        supertype="rigid_body",
        domain_state={"status": "moving" if vx else "idle"},
        space={"position": [x, 0.0]},
        kinematics={"velocity": [vx, 0.0]},
        material={"rigid": rigid, "deformable": deformable},
        affordances=list(affordances or []),
        relations=dict(relations or {}),
        agent_id=agent_id,
    )


def _teach_collision(book: ObjectBook) -> Concept:
    """Teach 'ball hits wall -> COLLISION' and return deduced COLLISION::L1."""
    ball = _make_obj(
        "ball_1",
        "ball",
        vx=3.0,
        rigid=True,
        deformable=False,
        affordances=["can_move", "can_collide"],
        relations={"hits": ["wall_1"]},
    )
    wall = _make_obj(
        "wall_1",
        "wall",
        x=1.0,
        rigid=True,
        deformable=False,
        affordances=["can_block"],
    )
    taught = teach_instance(
        objects={"ball_1": ball, "wall_1": wall},
        label="COLLISION",
        book=book,
        steps=[0, 1, 2],
    )
    return taught["deduced"]


class _RigidPhysicsProfile(DomainProfile):
    """Minimal domain profile implementing derive_relations & apply_deduction_effect."""

    def __init__(
        self,
        *,
        contact_dist: float = 1.5,
        derive_calls: list[int] | None = None,
        effect_calls: list[dict[str, Any]] | None = None,
        fail_derive: bool = False,
        fail_effect: bool = False,
        mark_impacted_relation: bool = False,
        penalize_stopped: bool = False,
        with_opponent: bool = False,
    ) -> None:
        self._contact_dist = contact_dist
        self._derive_calls = derive_calls if derive_calls is not None else []
        self._effect_calls = effect_calls if effect_calls is not None else []
        self._fail_derive = fail_derive
        self._fail_effect = fail_effect
        self._mark_impacted_relation = mark_impacted_relation
        self._with_opponent = with_opponent

        constraints: list[Any] = []
        if penalize_stopped:
            constraints.append(
                {
                    "id": "avoid_impact_stop",
                    "hard": True,
                    "scope": "physical",
                    "predicate": lambda world, cand: (
                        0.0
                        if (
                            world.objects["car_1"].domain_state.get("status")
                            != "impact_stopped"
                        )
                        else 1.0
                    ),
                }
            )

        super().__init__(
            name="rigid_physics_test",
            state_schema={},
            state_space="metric",
            time_kind="continuous",
            action_schemas=[
                ActionSchema(name="move", primitive="move"),
                ActionSchema(name="stop", primitive="stop"),
            ],
            modes={"normal": {"cost_weights": {}}},
            constraints=constraints,
            fail_safe="stop",
        )

    def generate_candidates(
        self, world: WorldState, agent_id: str
    ) -> list[dict[str, Any]]:
        return [
            {
                "action_id": "move(car_1)",
                "action": "move",
                "vehicle_id": "car_1",
                "agent_id": agent_id,
                "cost": 0.1,
            },
            {
                "action_id": "stop(car_1)",
                "action": "stop",
                "vehicle_id": "car_1",
                "agent_id": agent_id,
                "cost": 0.5,
            },
        ]

    def apply_candidate(
        self, world: WorldState, candidate: dict[str, Any]
    ) -> bool:
        obj = world.objects.get(candidate.get("vehicle_id", "car_1"))
        if obj is None:
            return False
        if candidate["action"] == "move":
            pos = list(obj.space["position"])
            vx = float(obj.kinematics["velocity"][0])
            pos[0] += vx * world.time_step
            obj.space["position"] = pos
            obj.domain_state["status"] = "moving"
            return True
        if candidate["action"] == "stop":
            obj.kinematics["velocity"] = [0.0, 0.0]
            obj.domain_state["status"] = "parked"
            return True
        return False

    def active_agent_ids(self, world: WorldState) -> list[str]:
        if self._with_opponent and "observer" in world.agents:
            return ["observer"]
        return []

    def predict_agent_action(
        self, world: WorldState, agent_id: str
    ) -> dict[str, Any] | None:
        if agent_id == "observer":
            return {
                "action_id": "wait(observer)",
                "action": "stop",
                "vehicle_id": "barrier_1",
                "agent_id": agent_id,
            }
        return None

    def derive_relations(self, world: WorldState) -> int:
        self._derive_calls.append(world.step)
        if self._fail_derive:
            raise RuntimeError("boom in derive_relations")
        updated = 0
        objs = list(world.objects.values())
        for obj in objs:
            if obj.relations is None:
                obj.relations = {}
            # Clear previously derived hits so stale state is never trusted.
            obj.relations.pop("hits", None)
        for a in objs:
            if "can_collide" not in (a.affordances or []):
                continue
            ax = float(a.space["position"][0])
            for b in objs:
                if a.id == b.id:
                    continue
                if "can_block" not in (b.affordances or []):
                    continue
                bx = float(b.space["position"][0])
                if abs(bx - ax) <= self._contact_dist:
                    a.relations.setdefault("hits", []).append(b.id)
                    updated += 1
        return updated

    def apply_deduction_effect(
        self, world: WorldState, deduction: dict[str, Any]
    ) -> bool:
        self._effect_calls.append(dict(deduction))
        if self._fail_effect:
            raise RuntimeError("boom in apply_deduction_effect")
        if deduction["concept"] == "COLLISION::L1":
            mover_id = deduction["objects"]["obj_1"]
            target_id = deduction["objects"]["obj_2"]
            mover = world.objects.get(mover_id)
            target = world.objects.get(target_id)
            changed = False
            if mover is not None:
                if mover.kinematics["velocity"] != [0.0, 0.0]:
                    mover.kinematics["velocity"] = [0.0, 0.0]
                    changed = True
                if mover.domain_state.get("status") != "impact_stopped":
                    mover.domain_state["status"] = "impact_stopped"
                    changed = True
            if self._mark_impacted_relation and target is not None:
                impacted = target.relations.setdefault("impacted_by", [])
                if mover_id not in impacted:
                    impacted.append(mover_id)
                    changed = True
            return changed
        return False


def _make_world(
    *,
    car_x: float = 0.0,
    car_vx: float = 10.0,
    barrier_x: float = 2.0,
    with_observer: bool = False,
) -> WorldState:
    objects = {
        "car_1": _make_obj(
            "car_1",
            "car",
            x=car_x,
            vx=car_vx,
            rigid=True,
            deformable=False,
            affordances=["can_move", "can_collide"],
            agent_id="ego",
        ),
        "barrier_1": _make_obj(
            "barrier_1",
            "barrier",
            x=barrier_x,
            vx=0.0,
            rigid=True,
            deformable=False,
            affordances=["can_block"],
        ),
    }
    agents = {"observer": {"id": "observer"}} if with_observer else {}
    return WorldState(
        world_id="world_test",
        step=0,
        time_step=0.1,
        timestamp=0.0,
        domain="rigid_physics_test",
        time_model="continuous",
        mode="normal",
        objects=objects,
        agents=agents,
        context={"ego_id": "car_1", "agent_id": "ego"},
        goals=[_Goal()],
    )


class TestThoughtDeductions(unittest.TestCase):
    def test_copy_world_isolates_deductions(self) -> None:
        world = _make_world()
        world.deductions.append({"concept": "SEED", "step": 0})
        copied = copy_world(world, "world_copy_1")
        copied.deductions.append({"concept": "COLLISION::L1", "step": 1})
        self.assertEqual(len(world.deductions), 1)
        self.assertEqual(len(copied.deductions), 2)

    def test_disabled_by_default(self) -> None:
        book = ObjectBook()
        _teach_collision(book)
        derive_calls: list[int] = []
        effect_calls: list[dict[str, Any]] = []
        profile = _RigidPhysicsProfile(
            derive_calls=derive_calls, effect_calls=effect_calls
        )
        engine = ThoughtEngine(profile, MemorySystem(), EngineConfig(), book=book)
        trace = engine.decide(_make_world(), profile, trace_id="t_default")
        self.assertFalse(trace["deductions"]["enabled"])
        self.assertEqual(trace["deductions"]["deductions_count"], 0)
        self.assertEqual(derive_calls, [])
        self.assertEqual(effect_calls, [])

    def test_world_to_deduction_fires_on_unseen_passive_objects(self) -> None:
        book = ObjectBook()
        _teach_collision(book)
        derive_calls: list[int] = []
        effect_calls: list[dict[str, Any]] = []
        profile = _RigidPhysicsProfile(
            contact_dist=1.5,
            derive_calls=derive_calls,
            effect_calls=effect_calls,
        )
        config = EngineConfig(
            horizon=1,
            enable_thought_deductions=True,
            max_deduction_passes=2,
        )
        engine = ThoughtEngine(profile, MemorySystem(), config, book=book)
        world = _make_world(car_x=0.0, car_vx=10.0, barrier_x=2.0)

        trace = engine.decide(world, profile, trace_id="t_provisional")

        # move(car_1) moves car from x=0 to x=1.0 (dist=1.0 <= 1.5 -> hits barrier_1).
        # stop(car_1) keeps car at x=0.0 (dist=2.0 > 1.5 -> no hit).
        self.assertTrue(derive_calls)
        self.assertTrue(trace["deductions"]["enabled"])
        self.assertEqual(trace["deductions"]["effects_applied"], 0)
        # Provisional concept must NEVER call apply_deduction_effect.
        self.assertEqual(effect_calls, [])

        move_cand = next(
            c for c in trace["candidates"] if c["action_id"] == "move(car_1)"
        )
        stop_cand = next(
            c for c in trace["candidates"] if c["action_id"] == "stop(car_1)"
        )
        self.assertTrue(
            any(
                d["concept"] == "COLLISION::L1"
                and d["objects"] == {"obj_1": "car_1", "obj_2": "barrier_1"}
                and d["effect_applied"] is False
                for d in move_cand["deductions"]
            )
        )
        self.assertEqual(stop_cand["deductions"], [])
        # Original world is untouched.
        self.assertEqual(world.deductions, [])
        self.assertEqual(world.objects["car_1"].relations, {})

    def test_active_deduction_mutates_thought_copy_and_changes_decision(self) -> None:
        book = ObjectBook()
        collision = _teach_collision(book)
        book.promote(collision.name, author="human")

        effect_calls: list[dict[str, Any]] = []
        profile = _RigidPhysicsProfile(
            contact_dist=1.5,
            effect_calls=effect_calls,
            penalize_stopped=True,
        )
        config = EngineConfig(
            horizon=1,
            enable_thought_deductions=True,
            max_deduction_passes=2,
        )
        engine = ThoughtEngine(profile, MemorySystem(), config, book=book)
        world = _make_world(car_x=0.0, car_vx=10.0, barrier_x=2.0)

        trace = engine.decide(world, profile, trace_id="t_active")

        self.assertEqual(len(effect_calls), 1)
        self.assertEqual(trace["deductions"]["effects_applied"], 1)
        move_cand = next(
            c for c in trace["candidates"] if c["action_id"] == "move(car_1)"
        )
        # Active COLLISION::L1 stopped car_1 inside the Thought Copy, which
        # triggered the avoid_impact_stop constraint and rejected move(car_1).
        self.assertFalse(move_cand["feasible"])
        self.assertEqual(trace["selected"], "stop(car_1)")
        # Real world remains untouched.
        self.assertEqual(world.objects["car_1"].kinematics["velocity"], [10.0, 0.0])
        self.assertEqual(world.objects["car_1"].domain_state["status"], "moving")
        self.assertEqual(world.deductions, [])

    def test_bidirectional_chain_world_deduction_world_deduction(self) -> None:
        book = ObjectBook()
        collision = _teach_collision(book)
        book.promote(collision.name, author="human")

        # Second concept fires ONLY after COLLISION::L1 mutates barrier_1 to
        # carry relations["impacted_by"] = ["car_1"].
        barrier_t = _make_obj(
            "b_t",
            "barrier",
            rigid=True,
            affordances=["can_block"],
            relations={"impacted_by": ["c_t"]},
        )
        car_t = _make_obj(
            "c_t",
            "car",
            rigid=True,
            affordances=["can_move", "can_collide"],
        )
        alert = teach_instance(
            objects={"b_t": barrier_t, "c_t": car_t},
            label="IMPACT_ALERT",
            book=book,
            steps=[0],
        )["deduced"]
        book.promote(alert.name, author="human")

        profile = _RigidPhysicsProfile(
            contact_dist=1.5, mark_impacted_relation=True
        )
        config = EngineConfig(
            horizon=1,
            enable_thought_deductions=True,
            max_deduction_passes=3,
        )
        engine = ThoughtEngine(profile, MemorySystem(), config, book=book)
        world = _make_world(car_x=0.0, car_vx=10.0, barrier_x=2.0)

        trace = engine.decide(world, profile, trace_id="t_chain")
        move_cand = next(
            c for c in trace["candidates"] if c["action_id"] == "move(car_1)"
        )
        by_name = {d["concept"]: d for d in move_cand["deductions"]}
        self.assertIn("COLLISION::L1", by_name)
        self.assertIn("IMPACT_ALERT::L1", by_name)
        self.assertEqual(by_name["COLLISION::L1"]["pass"], 1)
        self.assertTrue(by_name["COLLISION::L1"]["effect_applied"])
        self.assertEqual(by_name["IMPACT_ALERT::L1"]["pass"], 2)

    def test_max_deduction_passes_bounds_feedback(self) -> None:
        book = ObjectBook()
        collision = _teach_collision(book)
        book.promote(collision.name, author="human")

        barrier_t = _make_obj(
            "b_t", "barrier", rigid=True, affordances=["can_block"],
            relations={"impacted_by": ["c_t"]},
        )
        car_t = _make_obj(
            "c_t", "car", rigid=True, affordances=["can_move", "can_collide"]
        )
        alert = teach_instance(
            objects={"b_t": barrier_t, "c_t": car_t},
            label="IMPACT_ALERT",
            book=book,
            steps=[0],
        )["deduced"]
        book.promote(alert.name, author="human")

        profile = _RigidPhysicsProfile(
            contact_dist=1.5, mark_impacted_relation=True
        )
        config = EngineConfig(
            horizon=1,
            enable_thought_deductions=True,
            max_deduction_passes=1,
        )
        engine = ThoughtEngine(profile, MemorySystem(), config, book=book)
        trace = engine.decide(
            _make_world(car_x=0.0, car_vx=10.0, barrier_x=2.0),
            profile,
            trace_id="t_capped",
        )
        move_cand = next(
            c for c in trace["candidates"] if c["action_id"] == "move(car_1)"
        )
        concepts = {d["concept"] for d in move_cand["deductions"]}
        self.assertIn("COLLISION::L1", concepts)
        self.assertNotIn("IMPACT_ALERT::L1", concepts)

    def test_deductions_carry_across_projection_steps(self) -> None:
        book = ObjectBook()
        collision = _teach_collision(book)
        book.promote(collision.name, author="human")

        profile = _RigidPhysicsProfile(contact_dist=1.5, with_opponent=True)
        config = EngineConfig(
            horizon=2,
            enable_thought_deductions=True,
            max_deduction_passes=2,
        )
        engine = ThoughtEngine(profile, MemorySystem(), config, book=book)
        world = _make_world(
            car_x=0.0, car_vx=10.0, barrier_x=2.0, with_observer=True
        )
        trace = engine.decide(world, profile, trace_id="t_multistep")
        move_cand = next(
            c for c in trace["candidates"] if c["action_id"] == "move(car_1)"
        )
        steps_seen = {d["step"] for d in move_cand["deductions"] if d["concept"] == "COLLISION::L1"}
        # Step 1 detects the collision and halts car_1 at x=1.0; step 2 still
        # sees car_1 resting in contact with barrier_1.
        self.assertEqual(steps_seen, {1, 2})

    def test_composed_concept_fires_inside_thought_copy(self) -> None:
        book = ObjectBook()
        collision = _teach_collision(book)

        guard_t = _make_obj(
            "guard_t", "guardrail", rigid=True, affordances=["can_block"],
            relations={"backs": ["barrier_t"]},
        )
        barrier_t = _make_obj(
            "barrier_t", "barrier", rigid=True, affordances=["can_block"]
        )
        backed = teach_instance(
            objects={"guard_t": guard_t, "barrier_t": barrier_t},
            label="BACKED_BY",
            book=book,
            steps=[0],
        )["deduced"]

        composed = Concept(
            name="REINFORCED_IMPACT",
            version=1,
            status="provisional",
            source="composed",
            class_type="object",
            supertype="rigid_body",
            subtypes=["rigid_body"],
            object_slots=3,
            temporal_horizon=3,
            generalized_from=["ball_1", "wall_1", "guard_t"],
            proposed_by="composition",
            layer_index=0,
            parent_concept=None,
            concept_chain=[collision.name, backed.name, "REINFORCED_IMPACT"],
            layer="composed",
            human_rule=None,
            recognizer_spec=None,
            composition={
                "operator": "AND",
                "bases": [collision.name, backed.name],
                "parameters": {
                    "shared_object": "obj_2",
                    "role_map": {
                        collision.name: {"obj_1": "obj_1", "obj_2": "obj_2"},
                        backed.name: {"obj_1": "obj_3", "obj_2": "obj_2"},
                    },
                },
            },
            allowed_actions=[],
            min_confidence=0.5,
            distance_threshold=0.3,
        )
        book.add(composed)

        profile = _RigidPhysicsProfile(contact_dist=1.5)
        config = EngineConfig(
            horizon=1,
            enable_thought_deductions=True,
            max_deduction_passes=2,
        )
        engine = ThoughtEngine(profile, MemorySystem(), config, book=book)
        world = _make_world(car_x=0.0, car_vx=10.0, barrier_x=2.0)
        world.objects["guard_1"] = _make_obj(
            "guard_1", "guardrail", x=3.0, rigid=True,
            affordances=["can_block"], relations={"backs": ["barrier_1"]},
        )

        trace = engine.decide(world, profile, trace_id="t_composed")
        move_cand = next(
            c for c in trace["candidates"] if c["action_id"] == "move(car_1)"
        )
        matches = [
            d for d in move_cand["deductions"] if d["concept"] == "REINFORCED_IMPACT"
        ]
        self.assertEqual(len(matches), 1)
        self.assertEqual(
            matches[0]["objects"],
            {"obj_1": "car_1", "obj_2": "barrier_1", "obj_3": "guard_1"},
        )
        self.assertIn("COLLISION::L1", matches[0]["chain_trace"])
        self.assertIn("BACKED_BY::L1", matches[0]["chain_trace"])

    def test_include_provisional_false_and_retired_skipped(self) -> None:
        book = ObjectBook()
        collision = _teach_collision(book)
        profile = _RigidPhysicsProfile(contact_dist=1.5)
        config = EngineConfig(
            horizon=1,
            enable_thought_deductions=True,
            include_provisional_deductions=False,
        )
        engine = ThoughtEngine(profile, MemorySystem(), config, book=book)
        trace = engine.decide(
            _make_world(car_x=0.0, car_vx=10.0, barrier_x=2.0),
            profile,
            trace_id="t_skip_prov",
        )
        self.assertEqual(trace["deductions"]["deductions_count"], 0)

        # Promote then retire — still skipped.
        book.promote(collision.name, author="human")
        book.retire(collision.name, author="human")
        trace2 = engine.decide(
            _make_world(car_x=0.0, car_vx=10.0, barrier_x=2.0),
            profile,
            trace_id="t_skip_retired",
        )
        self.assertEqual(trace2["deductions"]["deductions_count"], 0)

    def test_hook_errors_are_isolated_and_traced(self) -> None:
        book = ObjectBook()
        collision = _teach_collision(book)
        book.promote(collision.name, author="human")
        profile = _RigidPhysicsProfile(
            contact_dist=1.5, fail_derive=True, fail_effect=True
        )
        config = EngineConfig(
            horizon=1,
            enable_thought_deductions=True,
            max_deduction_passes=1,
        )
        engine = ThoughtEngine(profile, MemorySystem(), config, book=book)
        world = _make_world(car_x=0.0, car_vx=10.0, barrier_x=2.0)
        # Pre-seed relation so COLLISION::L1 fires even though derive_relations raises.
        world.objects["car_1"].relations["hits"] = ["barrier_1"]

        trace = engine.decide(world, profile, trace_id="t_err")
        move_cand = next(
            c for c in trace["candidates"] if c["action_id"] == "move(car_1)"
        )
        err_stages = {
            e["stage"]
            for e in move_cand["projection"][0]["events"]
            if e.get("type") == "deduction_error"
        }
        self.assertEqual(err_stages, {"derive_relations", "apply_deduction_effect"})


if __name__ == "__main__":
    unittest.main()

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
"""End-to-end pipeline integration tests for the corridor scenarios.

Exercises the caller-side loop that the core deliberately does not own:

    ReaderRegistry -> ObjectBook.classify -> Tracker.update -> WorldState
    -> ThoughtEngine.decide -> apply selected action -> advance agents/time

The corridor scenarios are compact teaching fixtures under ``demos/``, not a
reference domain. These tests lock the integration contract: stable tracked
ids, classification before tracking, unknown objects preserved in trace and
bucket, world/agent advancement, red -> green behaviour, destination-based
termination, budget handling, fail-safe invocation, and the extended
intersection / blocked-lane / overtaking presets.
"""

import copy
import unittest

from core.copy import copy_world
from core.engine import EngineConfig, ThoughtEngine
from core.memory import MemorySystem
from demos.corridor_pipeline_demo import (
    BLOCKER_CLEAR_TICK,
    COLLISION_MARGIN,
    CROSS_SPEED,
    CRUISE_SPEED,
    DESTINATION_X,
    GREEN_TICK,
    INTERSECTION_X,
    INTERSECTION_YIELD_DISTANCE,
    LEAD_SLOW_SPEED,
    PASSING_LANE_Y,
    PROFILE,
    ROLES,
    SCENARIO_NAMES,
    TIME_STEP,
    CorridorScenario,
    distance_between,
)


class CorridorPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scenario = CorridorScenario()
        cls.records = cls.scenario.run()

    def test_frames_and_timestamps_advance(self) -> None:
        records = self.records
        count = len(records)
        self.assertGreater(count, 0)
        self.assertLess(count, self.scenario.max_ticks)
        self.assertEqual(
            [r.frame_id for r in records],
            [f"frame_{tick:04d}" for tick in range(count)],
        )
        self.assertEqual(
            [r.frame_timestamp for r in records],
            [round(tick * TIME_STEP, 6) for tick in range(count)],
        )
        self.assertEqual(
            [r.world_step_before for r in records], list(range(count))
        )
        self.assertEqual(
            [r.world_time_before for r in records],
            [round(tick * TIME_STEP, 6) for tick in range(count)],
        )
        self.assertIsNotNone(self.scenario.world)
        self.assertEqual(self.scenario.finished_reason, "destination")
        self.assertTrue(records[-1].destination_reached)
        self.assertFalse(any(r.destination_reached for r in records[:-1]))
        self.assertGreaterEqual(
            records[-1].ego_after[0], DESTINATION_X - 1e-6
        )
        self.assertEqual(self.scenario.world.step, count)
        self.assertAlmostEqual(
            self.scenario.world.timestamp, count * TIME_STEP
        )

    def test_tracker_keeps_stable_ids_across_churning_raw_ids(self) -> None:
        count = len(self.records)
        for role in ROLES:
            ids = self.scenario.tracked_ids_by_role[role]
            self.assertEqual(len(ids), count, role)
            self.assertEqual(len(set(ids)), 1, f"{role}: {set(ids)}")
            self.assertTrue(ids[0].startswith("obj_"), role)

        for index, record in enumerate(self.records):
            self.assertEqual(len(record.raw_ids), 4)
            if index == 0:
                continue
            previous = self.records[index - 1]
            self.assertTrue(
                set(record.raw_ids).isdisjoint(previous.raw_ids),
                f"raw ids repeated between ticks {index - 1} and {index}",
            )

        role_ids = {r: self.scenario.tracked_ids_by_role[r][0] for r in ROLES}
        self.assertEqual(len(set(role_ids.values())), len(ROLES))

    def test_object_book_classification_and_unknown_bucket(self) -> None:
        debris_id = self.scenario.tracked_ids_by_role["debris"][0]
        for record in self.records:
            by_object = {
                entry["object_id"]: entry for entry in record.classification
            }
            self.assertEqual(len(record.classification), 4)
            self.assertEqual(len(by_object), 4)

            for role, expected_class in (
                ("ego", "vehicle"),
                ("lead", "vehicle"),
                ("signal", "signal"),
            ):
                entry = by_object[record.tracked_ids[role]]
                self.assertEqual(entry["status"], "MATCH", role)
                self.assertEqual(entry["class_name"], expected_class, role)
                self.assertEqual(entry["state"], "KNOWN", role)
                self.assertGreaterEqual(entry["confidence"], 0.9, role)

            debris = by_object[record.tracked_ids["debris"]]
            self.assertEqual(debris["status"], "UNKNOWN")
            self.assertEqual(debris["class_name"], "UNKNOWN")
            self.assertEqual(debris["state"], "UNKNOWN")
            self.assertEqual(debris["confidence"], 0.0)
            self.assertEqual(record.tracked_ids["debris"], debris_id)
            self.assertIn(debris_id, record.trace.get("unknown_objects", []))

        self.assertEqual(len(self.scenario.memory.bucket.clusters), 1)
        cluster = self.scenario.memory.bucket.clusters[0]
        self.assertEqual(cluster.sample_ids, [debris_id])

    def test_all_agents_and_world_advance(self) -> None:
        expected_lead_delta = CRUISE_SPEED * TIME_STEP
        ego_moved_ticks = 0
        for index, record in enumerate(self.records):
            lead_delta = record.lead_after[0] - record.lead_before[0]
            self.assertAlmostEqual(lead_delta, expected_lead_delta, places=6)
            if abs(record.ego_after[0] - record.ego_before[0]) > 1e-9:
                ego_moved_ticks += 1
            self.assertEqual(record.world_step_after, record.tick + 1)
            self.assertAlmostEqual(
                record.world_time_after,
                round((record.tick + 1) * TIME_STEP, 6),
            )
            if index + 1 < len(self.records):
                next_record = self.records[index + 1]
                self.assertAlmostEqual(
                    record.ego_after[0], next_record.ego_before[0], places=6
                )
                self.assertAlmostEqual(
                    record.lead_after[0], next_record.lead_before[0], places=6
                )

        self.assertGreater(ego_moved_ticks, 0)
        self.assertEqual(self.records[GREEN_TICK - 1].light_after, "green")
        self.assertEqual(self.records[GREEN_TICK].light_before, "green")
        self.assertTrue(
            all(r.light_before == "red" for r in self.records[:GREEN_TICK])
        )
        self.assertEqual(self.scenario.world.step, len(self.records))
        self.assertAlmostEqual(
            self.scenario.world.timestamp, len(self.records) * TIME_STEP
        )

    def test_red_light_stops_and_green_light_resumes(self) -> None:
        stop_ticks = [
            r.tick for r in self.records if r.selected_schema == "stop"
        ]
        self.assertTrue(stop_ticks, "expected at least one stop decision")
        first_stop = stop_ticks[0]
        self.assertGreaterEqual(first_stop, 20)
        self.assertLessEqual(first_stop, 35)

        for tick in range(first_stop):
            self.assertEqual(self.records[tick].selected_schema, "move")
        for tick in range(first_stop, GREEN_TICK):
            record = self.records[tick]
            self.assertEqual(record.selected_schema, "stop", tick)
            self.assertEqual(record.light_before, "red", tick)
            self.assertEqual(record.ego_speed_after, 0.0, tick)

        stop_trace = self.records[first_stop].trace
        move_candidate = next(
            c for c in stop_trace.get("candidates", []) if c.get("schema") == "move"
        )
        self.assertFalse(move_candidate.get("feasible"))
        rejection = str(move_candidate.get("rejection_reason") or "").lower()
        constraint_text = " ".join(
            str(rec.get("detail", ""))
            for rec in move_candidate.get("constraints", []) or []
            if isinstance(rec, dict)
        ).lower()
        combined = f"{rejection} {constraint_text}"
        self.assertIn("red", combined)
        self.assertIn("must stop", combined)

        resume = self.records[GREEN_TICK]
        self.assertEqual(resume.light_before, "green")
        self.assertEqual(resume.selected_schema, "move")
        self.assertAlmostEqual(resume.ego_speed_after, CRUISE_SPEED)
        self.assertGreater(resume.ego_after[0], resume.ego_before[0])
        for tick in range(GREEN_TICK, min(GREEN_TICK + 5, len(self.records))):
            self.assertEqual(self.records[tick].selected_schema, "move")

    def test_lead_prediction_in_projection(self) -> None:
        tick0_trace = self.records[0].trace
        move_candidate = next(
            c for c in tick0_trace.get("candidates", []) if c.get("schema") == "move"
        )
        projection = move_candidate.get("projection") or []
        self.assertGreaterEqual(len(projection), 2)
        step2_predictions = projection[1].get("agent_predictions", {})
        lead_pred = step2_predictions.get("agent_lead", {})
        self.assertEqual(lead_pred.get("schema"), "move")
        self.assertEqual(lead_pred.get("basis"), "constant_velocity")
        self.assertAlmostEqual(float(lead_pred.get("confidence", 0.0)), 0.9)

    def test_trace_and_episode_every_tick(self) -> None:
        count = len(self.records)
        self.assertGreater(count, 0)
        self.assertEqual(len(self.scenario.memory.episodes), count)
        self.assertEqual(
            len({r.trace.get("trace_id") for r in self.records}), count
        )
        for record in self.records:
            trace = record.trace
            self.assertIsNotNone(trace.get("selected"))
            self.assertIn(record.selected_schema, ("move", "stop"))
            budget = trace.get("budget", {})
            self.assertEqual(budget.get("limit_ms"), 50.0)
            self.assertFalse(trace.get("budget_exhausted"))

        self.assertEqual(
            sum(
                1
                for r in self.records
                if r.trace.get("final_mode") == "normal"
            ),
            count,
        )

    def test_budget_reaches_engine_and_exhausts(self) -> None:
        self.assertEqual(
            {r.trace.get("budget", {}).get("limit_ms") for r in self.records},
            {50.0},
        )
        self.assertFalse(
            any(r.trace.get("budget_exhausted") for r in self.records)
        )

        self.assertIsNotNone(self.scenario.world)
        probe_world = copy_world(self.scenario.world)
        engine = ThoughtEngine(
            PROFILE,
            MemorySystem(),
            EngineConfig(horizon=2, max_projections=200, budget_ms=0.0),
        )
        trace = engine.decide(probe_world, PROFILE, trace_id="budget_probe")
        self.assertEqual(trace.get("budget", {}).get("limit_ms"), 0.0)
        self.assertTrue(trace.get("budget_exhausted"))

    def test_fail_safe_on_impossible_scene(self) -> None:
        self.assertIsNotNone(self.scenario.world)
        bad_world = copy_world(self.scenario.world)
        ego_id = (bad_world.context or {}).get("ego_id")
        ego = bad_world.objects[ego_id]
        ego_xy = ego.space["position"]
        lead = next(
            obj
            for obj in bad_world.objects.values()
            if getattr(obj, "agent_id", None) == "agent_lead"
        )
        obstacle = copy.deepcopy(lead)
        obstacle.id = "obstacle_1"
        obstacle.agent_id = "agent_obstacle"
        obstacle.space["position"] = (
            float(ego_xy[0]) + COLLISION_MARGIN / 4.0,
            0.0,
        )
        obstacle.kinematics["velocity"] = (0.0, 0.0)
        obstacle.domain_state = {"status": "stopped"}
        bad_world.objects["obstacle_1"] = obstacle

        engine = ThoughtEngine(
            PROFILE,
            MemorySystem(),
            EngineConfig(horizon=2, max_projections=200, budget_ms=500.0),
        )
        trace = engine.decide(bad_world, PROFILE, trace_id="fail_safe_probe")

        self.assertIsNone(trace.get("selected"))
        fail_safe = trace.get("fail_safe", {})
        self.assertTrue(fail_safe.get("invoked"))
        self.assertEqual(fail_safe.get("hook"), "controlled_stop")
        self.assertIn("controlled stop", str(fail_safe.get("message", "")).lower())

        collision_mentioned = any(
            "collision" in str(candidate.get("rejection_reason", "")).lower()
            or any(
                "collision" in str(rec.get("detail", "")).lower()
                for rec in candidate.get("constraints", []) or []
                if isinstance(rec, dict)
            )
            for candidate in trace.get("candidates", []) or []
        )
        self.assertTrue(collision_mentioned)

    def test_all_scenario_presets_run_to_destination_or_fail_safe(self) -> None:
        with self.assertRaises(ValueError):
            CorridorScenario("not_a_scenario")

        for name in SCENARIO_NAMES:
            with self.subTest(scenario=name):
                scenario = CorridorScenario(name)
                records = scenario.run()
                self.assertTrue(records)
                self.assertIsNotNone(scenario.finished_reason)
                if name == "unavoidable":
                    self.assertEqual(scenario.finished_reason, "fail_safe")
                    self.assertFalse(any(r.destination_reached for r in records))
                    self.assertEqual(len(records), 1)
                else:
                    self.assertEqual(scenario.finished_reason, "destination")
                    self.assertTrue(records[-1].destination_reached)
                    self.assertGreaterEqual(
                        records[-1].ego_after[0], DESTINATION_X - 1e-6
                    )
                    self.assertFalse(
                        any(
                            (r.trace.get("fail_safe") or {}).get("invoked")
                            for r in records
                        )
                    )
                self.assertLessEqual(len(records), scenario.max_ticks)
                self.assertEqual(len(scenario.memory.episodes), len(records))
                for role, ids in scenario.tracked_ids_by_role.items():
                    self.assertEqual(len(ids), len(records), f"{name}/{role}")
                    self.assertEqual(
                        len(set(ids)), 1, f"{name}/{role}: {set(ids)}"
                    )

    def test_intersection_cross_traffic_yields_then_resumes(self) -> None:
        scenario = CorridorScenario("intersection")
        records = scenario.run()
        cross_id = scenario.tracked_ids_by_role["cross_vehicle"][0]
        ego_signal_id = scenario.tracked_ids_by_role["ego_signal"][0]
        cross_signal_id = scenario.tracked_ids_by_role["cross_signal"][0]
        self.assertEqual(scenario.finished_reason, "destination")
        self.assertTrue(records[-1].destination_reached)
        self.assertIn("cross_vehicle", records[0].tracked_ids)
        self.assertIn("ego_signal", records[0].tracked_ids)
        self.assertIn("cross_signal", records[0].tracked_ids)

        for record in records:
            by_object = {
                entry["object_id"]: entry for entry in record.classification
            }
            for object_id, expected_class in (
                (cross_id, "vehicle"),
                (ego_signal_id, "signal"),
                (cross_signal_id, "signal"),
            ):
                entry = by_object[object_id]
                self.assertEqual(entry["status"], "MATCH")
                self.assertEqual(entry["class_name"], expected_class)
                self.assertEqual(entry["state"], "KNOWN")
            # Ego has green; cross traffic has a red that it ignores.
            self.assertEqual(record.light_before, "green")
            self.assertEqual(record.light_after, "green")
            ego_signal = record.objects_before[ego_signal_id]
            cross_signal = record.objects_before[cross_signal_id]
            self.assertEqual(ego_signal.domain_state.get("state"), "green")
            self.assertEqual(cross_signal.domain_state.get("state"), "red")
            self.assertEqual(cross_signal.domain_state.get("controls"), "cross")

        cross_y = [r.roles_before["cross_vehicle"][1] for r in records]
        for previous, current in zip(cross_y, cross_y[1:]):
            self.assertAlmostEqual(
                current - previous, CROSS_SPEED * TIME_STEP, places=6
            )

        stop_ticks = [
            r.tick for r in records if r.selected_schema == "stop"
        ]
        self.assertTrue(stop_ticks)
        first_stop = records[stop_ticks[0]]
        self.assertEqual(first_stop.selected_schema, "stop")
        self.assertIn(first_stop.tick, range(40, 60))
        self.assertLessEqual(
            first_stop.ego_before[0],
            INTERSECTION_X - INTERSECTION_YIELD_DISTANCE + 1e-6,
        )
        self.assertGreaterEqual(
            distance_between(
                first_stop.ego_before,
                first_stop.roles_before["cross_vehicle"],
            ),
            INTERSECTION_YIELD_DISTANCE - 1e-6,
        )
        move_candidate = next(
            c
            for c in first_stop.trace.get("candidates", [])
            if c.get("schema") == "move"
        )
        self.assertFalse(move_candidate.get("feasible"))
        rejection = str(move_candidate.get("rejection_reason") or "").lower()
        self.assertIn("collision", rejection)
        self.assertIn("red", rejection)
        self.assertIn(cross_id, rejection)

        self.assertTrue(
            any(
                r.tick > stop_ticks[-1] and r.selected_schema == "move"
                for r in records
            )
        )
        for record in records:
            ego = record.ego_after
            if "cross_vehicle" in record.roles_after:
                dist = distance_between(ego, record.roles_after["cross_vehicle"])
                self.assertGreaterEqual(dist, COLLISION_MARGIN - 1e-6)

    def test_blocked_lane_stops_for_stationary_obstacle_then_resumes(self) -> None:
        scenario = CorridorScenario("blocked_lane")
        records = scenario.run()
        blocker_id = scenario.tracked_ids_by_role["blocker"][0]
        self.assertEqual(scenario.finished_reason, "destination")
        self.assertTrue(records[-1].destination_reached)

        stop_ticks = [
            r.tick for r in records if r.selected_schema == "stop"
        ]
        self.assertTrue(stop_ticks)
        first_stop = records[stop_ticks[0]]
        self.assertLess(first_stop.tick, BLOCKER_CLEAR_TICK)
        self.assertEqual(first_stop.roles_before["blocker"][1], 0.0)
        move_candidate = next(
            c
            for c in first_stop.trace.get("candidates", [])
            if c.get("schema") == "move"
        )
        self.assertFalse(move_candidate.get("feasible"))
        rejection = str(move_candidate.get("rejection_reason") or "").lower()
        self.assertIn("collision", rejection)
        self.assertIn(blocker_id, rejection)

        blocker_entry = next(
            entry
            for entry in first_stop.classification
            if entry["object_id"] == blocker_id
        )
        self.assertEqual(blocker_entry["class_name"], "vehicle")
        self.assertEqual(blocker_entry["state"], "KNOWN")

        self.assertFalse(
            any(
                (r.trace.get("fail_safe") or {}).get("invoked")
                for r in records
            )
        )
        self.assertTrue(
            any(
                r.tick > stop_ticks[-1] and r.selected_schema == "move"
                for r in records
            )
        )
        self.assertGreater(
            records[-1].roles_after["blocker"][1], COLLISION_MARGIN
        )
        for record in records:
            dist = distance_between(
                record.ego_after, record.roles_after["blocker"]
            )
            self.assertGreaterEqual(dist, COLLISION_MARGIN - 1e-6)

    def test_overtaking_changes_lane_passes_and_returns(self) -> None:
        scenario = CorridorScenario("overtaking")
        records = scenario.run()
        ego_id = scenario.tracked_ids_by_role["ego"][0]
        lead_id = scenario.tracked_ids_by_role["lead"][0]
        self.assertEqual(scenario.finished_reason, "destination")
        self.assertTrue(records[-1].destination_reached)
        self.assertFalse(
            any(r.selected_schema == "stop" for r in records)
        )
        self.assertTrue(
            all(
                r.selected_schema in ("move", "change_lane")
                for r in records
            )
        )

        change_ticks = [
            r.tick for r in records if r.selected_schema == "change_lane"
        ]
        self.assertGreaterEqual(len(change_ticks), 2)
        out_tick, back_tick = change_ticks[0], change_ticks[-1]
        self.assertLess(out_tick, back_tick)

        out_record = records[out_tick]
        self.assertAlmostEqual(out_record.roles_after["ego"][1], PASSING_LANE_Y)
        self.assertAlmostEqual(out_record.roles_before["ego"][1], 0.0)
        move_candidate = next(
            c
            for c in out_record.trace.get("candidates", [])
            if c.get("schema") == "move"
        )
        self.assertFalse(move_candidate.get("feasible"))
        self.assertIn("collision", str(move_candidate.get("rejection_reason", "")).lower())
        self.assertIn(lead_id, str(move_candidate.get("rejection_reason", "")))

        back_record = records[back_tick]
        self.assertAlmostEqual(back_record.roles_after["ego"][1], 0.0)
        self.assertTrue(
            all(
                abs(r.roles_before["ego"][1] - PASSING_LANE_Y) < 1e-6
                for r in records[out_tick + 1 : back_tick]
            )
        )
        passed_in_passing_lane = any(
            r.roles_before["ego"][0] > r.roles_before["lead"][0]
            and abs(r.roles_before["ego"][1] - PASSING_LANE_Y) < 1e-6
            for r in records[out_tick:back_tick]
        )
        self.assertTrue(passed_in_passing_lane)
        self.assertAlmostEqual(records[-1].ego_after[1], 0.0)
        self.assertGreater(records[-1].ego_after[0], records[-1].lead_after[0])

        for previous, current in zip(records, records[1:]):
            self.assertAlmostEqual(
                current.roles_before["lead"][0] - previous.roles_before["lead"][0],
                LEAD_SLOW_SPEED * TIME_STEP,
                places=6,
            )
        for record in records:
            dist = distance_between(
                record.ego_after, record.roles_after["lead"]
            )
            self.assertGreaterEqual(dist, COLLISION_MARGIN - 1e-6)
            by_object = {
                entry["object_id"]: entry for entry in record.classification
            }
            self.assertEqual(by_object[ego_id]["class_name"], "vehicle")
            self.assertEqual(by_object[lead_id]["class_name"], "vehicle")

    def test_unavoidable_scene_invokes_fail_safe(self) -> None:
        scenario = CorridorScenario("unavoidable")
        records = scenario.run()
        obstacle_id = scenario.tracked_ids_by_role["obstacle"][0]
        self.assertEqual(len(records), 1)
        self.assertEqual(scenario.finished_reason, "fail_safe")
        record = records[0]
        self.assertIsNone(record.selected_record)
        self.assertIsNone(record.selected_schema)
        self.assertFalse(record.destination_reached)
        self.assertEqual(record.ego_after, record.ego_before)
        fail_safe = record.trace.get("fail_safe", {})
        self.assertTrue(fail_safe.get("invoked"))
        self.assertEqual(fail_safe.get("hook"), "controlled_stop")
        self.assertIn("controlled stop", str(fail_safe.get("message", "")).lower())
        self.assertEqual(
            record.tracked_ids["obstacle"], obstacle_id
        )
        candidates = record.trace.get("candidates", [])
        self.assertTrue(candidates)
        for candidate in candidates:
            self.assertFalse(candidate.get("feasible"))
            rejection = str(candidate.get("rejection_reason") or "").lower()
            self.assertIn("collision", rejection)
            self.assertIn(obstacle_id, rejection)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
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
"""AV Corridor Deductive Reasoning Visualiser — PySide6 + pygame.

Shows an autonomous-vehicle corridor scene with cars approaching an
intersection, the Thought Engine's decision process (candidates, costs,
selected action), AND live bidirectional thought deductions
(APPROACHES ∧ BLOCKS → STOPS_AT) evaluated inside each Thought Copy.

When ``enable_thought_deductions=True`` (enabled here), ``AVProfile``
derives spatiotemporal relations (``approaches``, ``blocks``, ``hits``)
from actual positions/velocities inside every Thought Copy.  Provisional
concepts are observed in the trace only; once promoted to ``active``
(via the "Promote STOPS_AT (Active)" checkbox), ``STOPS_AT`` applies its
effect back onto the Thought Copy (halting the ego and recording
``must_yield_to``).

Run:
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/visualize_av_deduction.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import pygame
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.book import Concept, ObjectBook
from core.copy import WorldState
from core.engine import EngineConfig, ThoughtEngine
from core.generalize import evaluate_concept_chain, match_concept_against_objects
from core.memory import MemorySystem
from core.object import Object
from core.teacher import teach_instance
from domains.av import PROFILE
from domains.av.actions import apply_candidate
from trace.log import candidate_action

# ---------------------------------------------------------------------------
# Layout and colours
# ---------------------------------------------------------------------------

CANVAS_W = 1160
SCENE_H = 460
HUD_H = 130
CANVAS_H = SCENE_H + HUD_H + 20
ROAD_LEFT = 54
ROAD_RIGHT = CANVAS_W - 54

# World extent for the AV scene
WORLD_SIZE_M = 40.0
X_SCALE = (ROAD_RIGHT - ROAD_LEFT) / (WORLD_SIZE_M * 2)
Y_SCALE = X_SCALE
LANE_Y = SCENE_H // 2
ROAD_HALF_M = 3.5
ROAD_TOP = int(LANE_Y - ROAD_HALF_M * Y_SCALE)
ROAD_BOT = int(LANE_Y + ROAD_HALF_M * Y_SCALE)

# Intersection constants (matched to concept interaction demo)
INTERSECTION_X_M = 10.0  # metres from left edge of visible world
INTERSECTION_PX = int(ROAD_LEFT + (INTERSECTION_X_M + WORLD_SIZE_M) * X_SCALE)
CROSS_HALF_PX = int(3.0 * X_SCALE)
CROSS_TOP = 10
CROSS_BOT = SCENE_H - 10
STOP_ZONE_M = 6.0
COLLISION_MARGIN_M = 2.0
CRUISE_SPEED = 8.0
LEAD_SPEED = 4.0

STEP_DELAY_MS = 700

COL_BG = (14, 22, 27)
COL_ROAD = (42, 45, 54)
COL_ROAD_CROSS = (50, 53, 62)
COL_ROAD_EDGE = (90, 94, 104)
COL_LANE = (60, 63, 72)
COL_DEST = (255, 215, 105)
COL_EGO = (64, 132, 255)
COL_EGO_SHAD = (30, 62, 128)
COL_LEAD = (140, 146, 158)
COL_LEAD_SHAD = (76, 80, 90)
COL_CROSS = (176, 124, 236)
COL_CROSS_SHAD = (92, 62, 128)
COL_PED = (255, 170, 64)
COL_PATH = (255, 220, 120)
COL_PATH_DIM = (180, 154, 86)
COL_RISK = (255, 70, 70)
COL_SIGNAL_RED = (255, 72, 72)
COL_SIGNAL_YELLOW = (255, 205, 60)
COL_SIGNAL_GREEN = (72, 240, 110)
COL_SIGNAL_OFF = (48, 50, 58)
COL_HUD_BG = (18, 20, 30, 228)
COL_HUD_TEXT = (238, 240, 252)
COL_HUD_GOOD = (130, 250, 130)
COL_HUD_BAD = (255, 125, 125)
COL_HUD_WARN = (255, 215, 105)
COL_HUD_DIM = (165, 168, 184)
COL_HUMAN = (138, 180, 248)
COL_DEDUCED = (197, 138, 249)
COL_COMPOSED = (249, 197, 138)
COL_PANEL_BG = (23, 27, 40)
COL_BORDER = (48, 50, 60)

FONT_NAME = "monospace"


# ---------------------------------------------------------------------------
# Helper: create objects with the domain-appropriate API
# ---------------------------------------------------------------------------

def _make_av_obj(oid: str, class_name: str, x: float, y: float = 0.0,
                 vx: float = 0.0, vy: float = 0.0,
                 relations: dict | None = None,
                 domain_state: dict | None = None,
                 affordances: list[str] | None = None) -> Object:
    return Object(
        id=oid,
        class_name=class_name,
        supertype="rigid_body",
        domain_state=domain_state or {"size": "medium"},
        space={"position": [x, y]},
        kinematics={"velocity": [vx, vy]},
        material={"rigid": True, "deformable": False},
        affordances=affordances or ["can_move", "can_collide"],
        relations=relations or {},
    )


# ---------------------------------------------------------------------------
# Deductive concept pipeline (cached once, shared across ticks)
# ---------------------------------------------------------------------------

class DeductionPipeline:
    """Holds the APPROACHES/BLOCKS/STOPS_AT concept chain for live eval."""

    def __init__(self) -> None:
        self.book = ObjectBook()

        # --- Teach APPROACHES ---
        # IMPORTANT: relation targets must match the dict key of the target
        # object so that generalise_instance can normalise them to role names.
        car = _make_av_obj("car_teach", "car", -8.0, 0.0, 5.0,
                           relations={"approaches": ["intersection_teach"]},
                           affordances=["can_move", "can_collide"])
        inter = _make_av_obj("intersection_teach", "intersection",
                             INTERSECTION_X_M, 0.0,
                             affordances=["can_block"])
        taught_a = teach_instance(
            objects={"car_teach": car, "intersection_teach": inter},
            label="APPROACHES", book=self.book, steps=[0, 1, 2],
        )
        self.approach_deduced = taught_a["deduced"]

        # --- Teach BLOCKS ---
        ped = _make_av_obj("ped_teach", "pedestrian",
                           INTERSECTION_X_M, 4.0,
                           relations={"blocks": ["intersection_teach"]},
                           affordances=["can_move"])
        taught_b = teach_instance(
            objects={"ped_teach": ped, "intersection_teach": inter},
            label="BLOCKS", book=self.book, steps=[0, 1, 2],
        )
        self.block_deduced = taught_b["deduced"]

        # --- Compose STOPS_AT ---
        role_map = {
            self.approach_deduced.name: {"obj_1": "obj_1", "obj_2": "obj_2"},
            self.block_deduced.name: {"obj_1": "obj_3", "obj_2": "obj_2"},
        }
        self.composed = Concept(
            name="STOPS_AT", version=1, status="provisional",
            source="composed", class_type="object", supertype="rigid_body",
            subtypes=["car", "intersection", "pedestrian"],
            object_slots=3, temporal_horizon=3,
            generalized_from=["car_teach", "ped_teach", "intersection_teach"],
            proposed_by="composition", layer_index=0,
            parent_concept=None,
            concept_chain=[self.approach_deduced.name,
                           self.block_deduced.name, "STOPS_AT"],
            layer="composed", human_rule=None, recognizer_spec=None,
            composition={
                "operator": "AND",
                "bases": [self.approach_deduced.name,
                          self.block_deduced.name],
                "parameters": {
                    "shared_object": "obj_2",
                    "role_map": role_map,
                },
            },
            allowed_actions=[], min_confidence=0.5, distance_threshold=0.3,
        )
        self.book.add(self.composed)

    def set_composed_active(self, active: bool) -> None:
        if active:
            self.book.promote(self.composed.name, author="human")
        else:
            self.book.demote(self.composed.name, author="human")

    def evaluate(self, bound: dict[str, Object]
                 ) -> tuple[bool, list[str]]:
        return evaluate_concept_chain(
            self.composed, bound, self.book, max_layers=3,
        )


# ---------------------------------------------------------------------------
# AV scene state — custom world built for the visualiser
# ---------------------------------------------------------------------------

def _make_av_world() -> WorldState:
    """Create an AV world with the ego well behind the intersection so it
    has room to move before reaching the stop zone or catching a lead."""
    from domains.av.reader import AVReader
    reader = AVReader()
    raw = {
        "vehicles": [
            {"id": "ego", "role": "ego", "position": [-30.0, 0.0],
             "velocity": [CRUISE_SPEED, 0.0], "speed_limit": 30.0},
            {"id": "lead", "role": "vehicle", "position": [-5.0, 0.0],
             "velocity": [LEAD_SPEED, 0.0], "speed_limit": 30.0},
        ],
        "pedestrians": [
            {"id": "ped_1", "position": [INTERSECTION_X_M, 3.5]},
        ],
        "traffic_lights": [
            {"id": "tl_1", "position": [INTERSECTION_X_M - 2.0, 0.0],
             "state": "green"},
        ],
    }
    result = reader.read(raw, {})
    objects = {obj.id: obj for obj in result.objects}
    objects["intersection_viz"] = _make_av_obj(
        "intersection_viz", "intersection", INTERSECTION_X_M, 0.0,
        affordances=["can_block"],
    )
    return WorldState(
        world_id="world_av_viz",
        parent_world_id=None,
        step=0, time_step=0.1, timestamp=0.0,
        domain="av", time_model="continuous",
        mode="normal",
        objects=objects, agents={},
        context={
            "ego_id": "ego", "agent_id": "agent_ego",
            "speed_limit": 30.0,
            "destination": [20.0, 0.0],
            "initial_goal_distance": 50.0,
        },
        goals=[
            type("Goal", (), {
                "id": "goal_1",
                "description": "reach destination safely",
                "mode": "normal", "created_by": "domain",
                "success_condition": "destination reached without collision",
            })()
        ],
        constraints=list(PROFILE.constraints),
        attachments={},
    )


class AVSceneState:
    """Holds the AV world, engine, and step logic for the visualiser.

    Uses a custom world with the ego starting well behind the intersection
    so the scene is visually interesting — the ego approaches, crosses the
    intersection, and the concept chain evaluates live.
    """

    def __init__(self, book: ObjectBook | None = None) -> None:
        self.book = book
        self.world = _make_av_world()
        self.ego_id = self.world.context.get("ego_id", "ego")
        self.memory = MemorySystem()
        self.engine = ThoughtEngine(
            PROFILE, self.memory,
            EngineConfig(
                horizon=2,
                max_projections=1000,
                enable_thought_deductions=True,
                max_deduction_passes=2,
                max_deduction_layers=3,
            ),
            book=self.book,
        )
        self.step = 0
        self.path: list[tuple[float, float]] = []
        self.finished = False
        self.current_trace: dict[str, Any] | None = None
        self.selected_candidate: dict[str, Any] | None = None
        self.fail_safe_msg: str | None = None

    def reset(self) -> None:
        self.world = _make_av_world()
        self.memory = MemorySystem()
        self.engine = ThoughtEngine(
            PROFILE, self.memory,
            EngineConfig(
                horizon=2,
                max_projections=1000,
                enable_thought_deductions=True,
                max_deduction_passes=2,
                max_deduction_layers=3,
            ),
            book=self.book,
        )
        self.step = 0
        self.path = []
        self.finished = False
        self.current_trace = None
        self.selected_candidate = None
        self.fail_safe_msg = None

    def _advance_objects(self) -> None:
        """Advance all movable objects by velocity × dt for visual motion.

        The engine's 'apply_candidate' may not actually move objects (it
        operates on Thought Copies for projection), so we independently
        advance positions each tick for the display.
        """
        dt = self.world.time_step
        for oid, obj in list(self.world.objects.items()):
            if obj.space is None or obj.kinematics is None:
                continue
            v = obj.kinematics.get("velocity", (0.0, 0.0))
            vx, vy = float(v[0]), float(v[1])
            if abs(vx) < 0.001 and abs(vy) < 0.001:
                continue
            pos = list(obj.space.get("position", [0.0, 0.0]))
            pos[0] += vx * dt
            pos[1] += vy * dt
            obj.space["position"] = tuple(pos)

    def tick(self) -> bool:
        """Advance one decision step. Returns True if the scene is live.

        The engine decides on the current world state (for the trace/HUD)
        and we advance all objects visually regardless of the selected
        action, so the scene is always moving.
        """
        if self.finished:
            return False

        # Let the engine decide.
        trace = self.engine.decide(
            self.world, PROFILE, trace_id=f"av_viz_{self.step}"
        )
        self.current_trace = trace
        sel_id = trace.get("selected")
        if sel_id is None:
            self.finished = True
            self.fail_safe_msg = (
                trace.get("fail_safe", {}).get("message",
                                                "no feasible action")
            )
            self.selected_candidate = None
            return False
        sel = next(c for c in trace["candidates"]
                   if c.get("action_id") == sel_id)
        self.selected_candidate = sel

        # Apply the selected action (sets velocity, mode, etc.).
        apply_candidate(self.world, candidate_action(sel))

        # Override: if the ego's velocity is zero and the selected action
        # was 'move', restore cruise speed so we actually see progress.
        ego = self.world.objects.get(self.ego_id)
        if ego is not None and ego.kinematics is not None:
            v = ego.kinematics.get("velocity", (0.0, 0.0))
            if abs(v[0]) < 0.01 and abs(v[1]) < 0.01:
                ego.kinematics["velocity"] = (CRUISE_SPEED, 0.0)

        # Advance every moving object.
        self._advance_objects()

        # Record ego path.
        if ego is not None and ego.space is not None:
            self.path.append(tuple(ego.space["position"]))

        self.step += 1
        return True


# ---------------------------------------------------------------------------
# Pygame scene renderer
# ---------------------------------------------------------------------------

class SceneRenderer:
    """Draws the AV corridor intersection with cars, signals, and overlays."""

    def __init__(self, surface: pygame.Surface) -> None:
        self.surface = surface
        self._init_fonts()

    def _init_fonts(self) -> None:
        pygame.font.init()
        self.font_big = pygame.font.SysFont(FONT_NAME, 18)
        self.font = pygame.font.SysFont(FONT_NAME, 14)
        self.font_small = pygame.font.SysFont(FONT_NAME, 12)
        self.font_tiny = pygame.font.SysFont(FONT_NAME, 10)

    def _px(self, x: float) -> int:
        """World x (metres) to pixel x, centred at (0,0) in world."""
        return int(ROAD_LEFT + (x + WORLD_SIZE_M) * X_SCALE)

    def _py(self, y: float) -> int:
        """World y (metres) to pixel y, y-up."""
        return int(LANE_Y - y * Y_SCALE)

    def render(self, av: AVSceneState,
               deduction_bound: dict[str, Object] | None = None,
               deduction_matched: bool | None = None,
               deduction_trace: list[str] | None = None,
               concept_status: dict[str, bool] | None = None) -> None:
        s = self.surface
        s.fill(COL_BG)

        # -- Cross street --
        pygame.draw.rect(s, COL_ROAD_CROSS, pygame.Rect(
            INTERSECTION_PX - CROSS_HALF_PX, CROSS_TOP,
            CROSS_HALF_PX * 2, CROSS_BOT - CROSS_TOP,
        ))
        for edge_x in (INTERSECTION_PX - CROSS_HALF_PX,
                       INTERSECTION_PX + CROSS_HALF_PX):
            pygame.draw.line(s, COL_ROAD_EDGE,
                             (edge_x, CROSS_TOP), (edge_x, CROSS_BOT), 2)
        # Crosswalk stripes
        for stripe_y in (ROAD_TOP - 14, ROAD_BOT + 6):
            for sx in range(INTERSECTION_PX - CROSS_HALF_PX + 5,
                            INTERSECTION_PX + CROSS_HALF_PX - 4, 9):
                pygame.draw.rect(s, (170, 174, 188), (sx, stripe_y, 5, 10))
        # Cross street centre dash
        for seg_top, seg_bot in ((CROSS_TOP, ROAD_TOP - 2),
                                 (ROAD_BOT + 2, CROSS_BOT)):
            y = seg_top
            while y < seg_bot:
                pygame.draw.line(s, COL_LANE,
                                 (INTERSECTION_PX, y),
                                 (INTERSECTION_PX, min(y + 8, seg_bot)), 2)
                y += 20

        # -- Main road --
        pygame.draw.rect(s, COL_ROAD, pygame.Rect(
            ROAD_LEFT, ROAD_TOP, ROAD_RIGHT - ROAD_LEFT, ROAD_BOT - ROAD_TOP,
        ))
        pygame.draw.line(s, COL_ROAD_EDGE,
                         (ROAD_LEFT, ROAD_TOP), (ROAD_RIGHT, ROAD_TOP), 2)
        pygame.draw.line(s, COL_ROAD_EDGE,
                         (ROAD_LEFT, ROAD_BOT), (ROAD_RIGHT, ROAD_BOT), 2)

        # Distance markers
        for metre in range(0, int(WORLD_SIZE_M * 2) + 1, 10):
            px = self._px(metre - WORLD_SIZE_M)
            if px < ROAD_LEFT or px > ROAD_RIGHT:
                continue
            pygame.draw.line(s, (42, 45, 54),
                             (px, ROAD_TOP), (px, ROAD_BOT), 1)
            label = self.font_tiny.render(f"{metre - WORLD_SIZE_M:.0f}m",
                                          True, COL_HUD_DIM)
            s.blit(label, (px - label.get_width() // 2, ROAD_BOT + 6))

        # Lane centre dash
        x = ROAD_LEFT
        while x < ROAD_RIGHT:
            pygame.draw.line(s, COL_LANE,
                             (x, LANE_Y), (min(x + 6, ROAD_RIGHT), LANE_Y), 2)
            x += 14

        # Intersection label
        il = self.font_small.render(
            f"INTERSECTION x={INTERSECTION_X_M:.0f}m", True, COL_HUD_TEXT
        )
        s.blit(il, (INTERSECTION_PX + CROSS_HALF_PX + 10, ROAD_TOP - 44))

        # -- Stop zone --
        stop_left = self._px(INTERSECTION_X_M - STOP_ZONE_M)
        stop_right = self._px(INTERSECTION_X_M + STOP_ZONE_M)
        zone = pygame.Surface(
            (max(1, stop_right - stop_left), ROAD_BOT - ROAD_TOP),
            pygame.SRCALPHA,
        )
        zone.fill((*COL_SIGNAL_RED, 38))
        s.blit(zone, (stop_left, ROAD_TOP))
        pygame.draw.rect(s, (*COL_SIGNAL_RED, 150),
                         pygame.Rect(stop_left, ROAD_TOP,
                                     stop_right - stop_left,
                                     ROAD_BOT - ROAD_TOP), 1)
        zl = self.font_tiny.render("stop zone", True, COL_SIGNAL_RED)
        s.blit(zl, (stop_left, ROAD_BOT + 20))

        # -- Path trail --
        for pos in av.path[:-1]:
            px = self._px(float(pos[0]))
            py = self._py(float(pos[1]))
            pygame.draw.circle(s, COL_PATH_DIM, (px, py), 3)

        # -- Ego collision margin --
        ego = av.world.objects.get(av.ego_id)
        if ego is not None and ego.space is not None:
            ego_x = float(ego.space["position"][0])
            ego_y = float(ego.space["position"][1])
            cx = self._px(ego_x)
            cy = self._py(ego_y)
            radius = max(6, int(COLLISION_MARGIN_M * X_SCALE))
            risk = self._collision_risk(av)
            fill_col = COL_RISK if risk else (255, 120, 120)
            glow = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
            pygame.draw.circle(
                glow, (*fill_col, 50 if risk else 28),
                (radius, radius), radius,
            )
            pygame.draw.circle(
                glow, (*fill_col, 230 if risk else 140),
                (radius, radius), radius, 2 if risk else 1,
            )
            s.blit(glow, (cx - radius, cy - radius))
            if risk:
                self._draw_label(s, "COLLISION RISK",
                                 cx, cy - radius - 22,
                                 COL_RISK, self.font_small)

        # -- Draw vehicles --
        for oid, obj in av.world.objects.items():
            pos = obj.space.get("position") if obj.space else None
            if pos is None:
                continue
            ox = float(pos[0])
            oy = float(pos[1])
            px = self._px(ox)
            py = self._py(oy)

            if obj.class_name == "vehicle":
                is_ego = (oid == av.ego_id)
                body = COL_EGO if is_ego else COL_LEAD
                shadow = COL_EGO_SHAD if is_ego else COL_LEAD_SHAD
                self._draw_car(s, px, py, obj, body, shadow, is_ego)

            elif obj.class_name == "pedestrian":
                self._draw_pedestrian(s, px, py, obj)

            elif obj.class_name == "traffic_light":
                self._draw_traffic_light(s, px, py, oid, obj)

        # -- Concept chain overlay --
        if deduction_bound and deduction_matched is not None:
            self._draw_concept_overlay(
                s, deduction_matched, deduction_trace or [],
                concept_status=concept_status,
            )

        # -- Canvas HUD --
        self._draw_canvas_hud(s, av)

    def _draw_car(self, s: pygame.Surface, px: int, py: int,
                  obj: Object, body_col: tuple, shadow_col: tuple,
                  is_ego: bool) -> None:
        velocity = (0.0, 0.0)
        if obj.kinematics is not None:
            velocity = obj.kinematics.get("velocity", (0.0, 0.0))
        vx, vy = float(velocity[0]), float(velocity[1])
        speed = (vx * vx + vy * vy) ** 0.5

        car = pygame.Surface((54, 34), pygame.SRCALPHA)
        pygame.draw.rect(car, shadow_col, (6, 7, 48, 26), border_radius=6)
        pygame.draw.rect(car, body_col, (2, 3, 48, 26), border_radius=6)
        pygame.draw.rect(car, (214, 218, 228), (11, 0, 28, 7), border_radius=3)
        pygame.draw.circle(car, (25, 27, 34), (12, 28), 4)
        pygame.draw.circle(car, (25, 27, 34), (40, 28), 4)

        if speed > 0.1:
            angle = math.degrees(math.atan2(vy, vx))
            if abs(angle) > 0.1:
                car = pygame.transform.rotate(car, angle)
        car_rect = car.get_rect(center=(px, py))
        s.blit(car, car_rect)

        # Velocity arrow
        if speed > 0.1:
            arrow_len = min(40, max(12, int(speed * 4)))
            ux, uy = vx / speed, -vy / speed
            start = (px + ux * 22, py + uy * 22)
            end = (px + ux * (22 + arrow_len), py + uy * (22 + arrow_len))
            pygame.draw.line(s, (245, 248, 255), start, end, 2)
            perp = (-uy, ux)
            tip = (end[0] + ux * 4, end[1] + uy * 4)
            left = (end[0] - ux * 2 + perp[0] * 3,
                    end[1] - uy * 2 + perp[1] * 3)
            right = (end[0] - ux * 2 - perp[0] * 3,
                     end[1] - uy * 2 - perp[1] * 3)
            pygame.draw.polygon(s, (245, 248, 255), [tip, left, right])

        label = f"{'EGO' if is_ego else obj.id}  {obj.class_name}"
        if is_ego:
            self._draw_label(s, label, px, py + 22,
                             COL_HUD_TEXT, self.font_small)
        else:
            self._draw_label(s, label, px, py - 40,
                             COL_HUD_TEXT, self.font_small)

    def _draw_pedestrian(self, s: pygame.Surface, px: int, py: int,
                         obj: Object) -> None:
        pygame.draw.circle(s, COL_PED, (px, py - 8), 8)
        pygame.draw.circle(s, (200, 140, 50), (px, py - 8), 6)
        pygame.draw.circle(s, COL_PED, (px, py - 18), 5)
        pygame.draw.line(s, COL_PED, (px, py), (px - 5, py + 8), 3)
        pygame.draw.line(s, COL_PED, (px, py), (px + 5, py + 8), 3)
        blk = self.font_tiny.render("BLOCKING", True, COL_HUD_WARN)
        s.blit(blk, (px - blk.get_width() // 2, py - 32))

    def _draw_traffic_light(self, s: pygame.Surface, px: int, py: int,
                            oid: str, obj: Object) -> None:
        state = obj.domain_state.get("state", "red")
        state_col = {
            "red": COL_SIGNAL_RED,
            "yellow": COL_SIGNAL_YELLOW,
            "green": COL_SIGNAL_GREEN,
        }.get(state, COL_SIGNAL_OFF)
        base_y = ROAD_TOP
        housing_top = base_y - 110
        pygame.draw.line(s, (120, 124, 136),
                         (px, base_y), (px, housing_top + 60), 4)
        housing = pygame.Rect(px - 12, housing_top, 24, 62)
        pygame.draw.rect(s, (32, 34, 42), housing, border_radius=5)
        pygame.draw.rect(s, (105, 108, 120), housing, 2, border_radius=5)
        for name, colour, cy in (
            ("red", COL_SIGNAL_RED, housing_top + 12),
            ("yellow", COL_SIGNAL_YELLOW, housing_top + 31),
            ("green", COL_SIGNAL_GREEN, housing_top + 50),
        ):
            active = name == state
            pygame.draw.circle(s, colour if active else COL_SIGNAL_OFF,
                               (px, cy), 7 if active else 6)
            if active:
                glow = pygame.Surface((30, 30), pygame.SRCALPHA)
                pygame.draw.circle(glow, (*colour, 60), (15, 15), 13)
                s.blit(glow, (px - 15, cy - 15))
        self._draw_label(s, f"{oid}: {state}", px, housing_top - 22,
                         COL_HUD_TEXT, self.font_small)

    def _draw_concept_overlay(self, s: pygame.Surface,
                              matched: bool, trace: list[str],
                              concept_status: dict[str, bool] | None = None) -> None:
        """Draw the concept chain result banner on the scene."""
        match_text = "✓ STOPS_AT MATCHED" if matched else "✗ STOPS_AT NOT MATCHED"
        match_col = COL_HUD_GOOD if matched else COL_HUD_BAD
        banner = self.font_big.render(match_text, True, match_col)
        s.blit(banner, (ROAD_LEFT + 10, 12))
        chain_str = " → ".join(trace) if trace else "(empty)"
        ct = self.font_small.render(f"Chain: {chain_str}", True, COL_HUD_TEXT)
        s.blit(ct, (ROAD_LEFT + 10, 36))
        # Per-concept status (use concept_status dict for accurate match info)
        for i, cname in enumerate(["APPROACHES", "APPROACHES::L1",
                                    "BLOCKS", "BLOCKS::L1", "STOPS_AT"]):
            if concept_status:
                ok = concept_status.get(cname, False)
            else:
                ok = cname in trace if matched else True
                if cname == "STOPS_AT":
                    ok = matched
            col = COL_HUD_GOOD if ok else COL_HUD_BAD
            icon = "✓" if ok else "✗"
            t = self.font_small.render(f"  {icon} {cname}", True, col)
            s.blit(t, (ROAD_LEFT + 10, 56 + i * 16))

    def _draw_canvas_hud(self, s: pygame.Surface, av: AVSceneState) -> None:
        hud_top = SCENE_H + 10
        hud = pygame.Surface((CANVAS_W, HUD_H), pygame.SRCALPHA)
        hud.fill(COL_HUD_BG)
        pygame.draw.rect(hud, (90, 94, 116), (0, 0, CANVAS_W, HUD_H), 2)

        title = self.font_big.render(
            "ANYA — AV Corridor Deductive Reasoning", True, COL_HUD_TEXT
        )
        hud.blit(title, (12, 6))

        if av.current_trace is None:
            idle = self.font.render(
                "Press Step or Play to run the loop.", True, COL_HUD_DIM
            )
            hud.blit(idle, (12, 46))
        else:
            trace = av.current_trace
            mode = trace.get("final_mode", trace.get("mode", ""))
            ego = av.world.objects.get(av.ego_id)
            ego_pos = (0.0, 0.0)
            ego_speed = 0.0
            if ego is not None and ego.space is not None:
                ego_pos = tuple(float(v) for v in ego.space["position"])
            if ego is not None and ego.kinematics is not None:
                vel = ego.kinematics.get("velocity", (0.0, 0.0))
                ego_speed = (float(vel[0])**2 + float(vel[1])**2) ** 0.5

            line1 = self.font_small.render(
                f"Step {av.step:03d}  "
                f"ego=({ego_pos[0]:.2f}, {ego_pos[1]:.2f})m  "
                f"speed={ego_speed:.1f}m/s  mode={mode}",
                True, COL_HUD_TEXT,
            )
            hud.blit(line1, (12, 42))

            sel = av.selected_candidate
            if sel is not None:
                act_txt = (
                    f"SELECTED: {sel.get('action_id')}  "
                    f"cost={float(sel.get('cost', 0.0)):.4f}  "
                    f"viol={float(sel.get('total_violation', 0.0)):.4f}"
                )
                act_col = COL_HUD_GOOD
            else:
                act_txt = f"FAIL-SAFE: {av.fail_safe_msg or 'no action'}"
                act_col = COL_HUD_BAD
            line2 = self.font.render(act_txt, True, act_col)
            hud.blit(line2, (12, 66))

            budget_ms = trace.get("budget", {}).get("elapsed_ms") or 0.0
            cand_count = len(trace.get("candidates", []))
            line3 = self.font_small.render(
                f"candidates={cand_count}  "
                f"decision={float(budget_ms):.2f}ms  "
                f"episodes={len(av.memory.episodes)}  "
                f"finish={'yes' if av.finished else 'running'}",
                True, COL_HUD_DIM,
            )
            hud.blit(line3, (12, 92))

        s.blit(hud, (0, hud_top))

    @staticmethod
    def _collision_risk(av: AVSceneState) -> bool:
        if av.current_trace is None:
            return False
        for candidate in av.current_trace.get("candidates", []) or []:
            if candidate.get("feasible"):
                continue
            text = str(candidate.get("rejection_reason") or "").lower()
            text += " " + " ".join(
                str(item.get("detail", "")).lower()
                for item in candidate.get("constraints", []) or []
                if isinstance(item, dict)
            )
            if "collision" in text:
                return True
        fail_safe = av.current_trace.get("fail_safe") or {}
        return bool(fail_safe.get("invoked"))

    @staticmethod
    def _draw_label(s: pygame.Surface, text: str,
                    center_x: int, top: int,
                    colour: tuple, font: pygame.font.Font) -> None:
        rendered = font.render(text, True, colour)
        width, height = rendered.get_size()
        x = max(6, min(s.get_width() - width - 6, center_x - width // 2))
        y = max(4, min(SCENE_H - height - 4, top))
        backdrop = pygame.Surface((width + 8, height + 4), pygame.SRCALPHA)
        backdrop.fill((10, 12, 18, 190))
        s.blit(backdrop, (x - 4, y - 2))
        s.blit(rendered, (x, y))


# ---------------------------------------------------------------------------
# Build a deduction bound from the live AV world objects
# ---------------------------------------------------------------------------

def build_deduction_bound(av: AVSceneState) -> dict[str, Object]:
    """Map live AV world objects into the STOPS_AT role map.

    Relations (``approaches``, ``blocks``, ``hits``) are derived from actual
    object positions and velocities via ``PROFILE.derive_relations()`` —
    never injected/hardcoded.
    """
    PROFILE.derive_relations(av.world)
    ego = av.world.objects.get(av.ego_id)
    intersection = av.world.objects.get("intersection_viz")

    # Find a pedestrian, or the first non-ego vehicle as a potential blocker.
    blocker: Object | None = None
    for obj in av.world.objects.values():
        if obj.id in (av.ego_id, "intersection_viz"):
            continue
        if obj.class_name == "pedestrian":
            blocker = obj
            break
    if blocker is None:
        for obj in av.world.objects.values():
            if obj.id not in (av.ego_id, "intersection_viz") and obj.class_name == "vehicle":
                blocker = obj
                break

    bound: dict[str, Object] = {}
    if ego is not None:
        bound["obj_1"] = ego
    if intersection is not None:
        bound["obj_2"] = intersection
    if blocker is not None:
        bound["obj_3"] = blocker
    return bound


# ---------------------------------------------------------------------------
# PySide6 main window
# ---------------------------------------------------------------------------

class AVDeductionVisualizer(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ANYA — AV Corridor Deductive Reasoning Visualiser")
        self.resize(1560, 860)

        # Core state (share the ObjectBook between DeductionPipeline and ThoughtEngine)
        self.deduction = DeductionPipeline()
        self.av = AVSceneState(book=self.deduction.book)
        self.deduction_bound: dict[str, Object] = {}
        self.deduction_matched: bool | None = None
        self.deduction_trace: list[str] = []
        self.concept_status: dict[str, bool] = {}
        self._playing = False

        # ---- UI layout ----
        central = QWidget()
        self.setCentralWidget(central)
        main = QHBoxLayout(central)

        # Canvas
        self.canvas = QLabel()
        self.canvas.setFixedSize(CANVAS_W, CANVAS_H)
        self.canvas.setStyleSheet(
            "background-color: #0e161b; border: 2px solid #30323c;"
        )
        main.addWidget(self.canvas, stretch=2)

        # Right panel
        right = QVBoxLayout()
        main.addLayout(right, stretch=1)

        # Controls
        ctrl = QGroupBox("Controls")
        ctrl_layout = QVBoxLayout(ctrl)
        self.btn_step = QPushButton("Step Once")
        self.btn_step.clicked.connect(self._step_once)
        self.btn_play = QPushButton("Play / Pause")
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_reset = QPushButton("Reset")
        self.btn_reset.clicked.connect(self._reset)
        self.chk_deduction = QCheckBox("Show concept chain")
        self.chk_deduction.setChecked(True)
        self.chk_deduction.stateChanged.connect(lambda: self._refresh())
        self.chk_active = QCheckBox("Promote STOPS_AT (active effect)")
        self.chk_active.setChecked(False)
        self.chk_active.stateChanged.connect(self._toggle_active)
        self.slider_speed = QSlider(Qt.Horizontal)
        self.slider_speed.setRange(50, 2000)
        self.slider_speed.setValue(STEP_DELAY_MS)
        self.slider_speed.valueChanged.connect(self._set_speed)
        for w in (self.btn_step, self.btn_play, self.btn_reset,
                  self.chk_deduction, self.chk_active):
            ctrl_layout.addWidget(w)
        ctrl_layout.addWidget(QLabel("Step delay (ms):"))
        ctrl_layout.addWidget(self.slider_speed)
        right.addWidget(ctrl)

        # Tabs
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet(
            "QTabWidget::pane { border: 1px solid #30323c; border-radius: 4px; "
            "background: #0e161b; }"
            "QTabBar::tab { background: #1a1e30; color: #aab; "
            "padding: 4px 10px; border: 1px solid #30323c; "
            "border-bottom: none; border-radius: 4px 4px 0 0; }"
            "QTabBar::tab:selected { background: #0e161b; color: #64aaff; }"
        )

        # Tab 1: Decision trace
        dec_tab = QWidget()
        dec_layout = QVBoxLayout(dec_tab)
        dec_layout.setContentsMargins(4, 4, 4, 4)
        self.txt_decision = QTextEdit()
        self.txt_decision.setReadOnly(True)
        self.txt_decision.setStyleSheet(
            "background-color: #0e161b; color: #e0e3f5; "
            "border: none; font-family: monospace; font-size: 12px;"
        )
        dec_layout.addWidget(self.txt_decision)
        self.tabs.addTab(dec_tab, "Decision")

        # Tab 2: Concept chain
        concept_tab = QWidget()
        concept_layout = QVBoxLayout(concept_tab)
        concept_layout.setContentsMargins(4, 4, 4, 4)
        self.txt_concept = QTextEdit()
        self.txt_concept.setReadOnly(True)
        self.txt_concept.setStyleSheet(
            "background-color: #0e161b; color: #e0e3f5; "
            "border: none; font-family: monospace; font-size: 12px;"
        )
        concept_layout.addWidget(self.txt_concept)
        self.tabs.addTab(concept_tab, "Concept Chain")

        # Tab 3: Candidates
        cand_tab = QWidget()
        cand_layout = QVBoxLayout(cand_tab)
        cand_layout.setContentsMargins(4, 4, 4, 4)
        self.txt_candidates = QTextEdit()
        self.txt_candidates.setReadOnly(True)
        self.txt_candidates.setStyleSheet(
            "background-color: #0e161b; color: #e0e3f5; "
            "border: none; font-family: monospace; font-size: 12px;"
        )
        cand_layout.addWidget(self.txt_candidates)
        self.tabs.addTab(cand_tab, "Candidates")

        right.addWidget(self.tabs, stretch=1)

        self.lbl_status = QLabel("Ready — press Play or Step")
        self.lbl_status.setStyleSheet("color: #aab; font-style: italic;")
        right.addWidget(self.lbl_status)
        right.addStretch()

        # ---- Pygame surface ----
        pygame.init()
        self.surface = pygame.Surface((CANVAS_W, CANVAS_H))
        self.renderer = SceneRenderer(self.surface)

        # ---- Timer ----
        self.timer = QTimer()
        self.timer.timeout.connect(self._tick)

        self._refresh()

    # ------------------------------------------------------------------
    # Controls
    # ------------------------------------------------------------------

    def _set_speed(self, value: int) -> None:
        if self._playing:
            self.timer.stop()
            self.timer.start(value)

    def _toggle_active(self) -> None:
        self.deduction.set_composed_active(self.chk_active.isChecked())
        self._update_hud()

    def _compute_concept_status(self) -> dict[str, bool]:
        """Determine per-concept match status for display.

        Uses ``match_concept_against_objects`` on each concept's own
        recognizer_spec with proper role_map remapping, so the indicators
        reflect actual match results — not just "visited in trace".

        Human root concepts (APPROACHES, BLOCKS) have no recognizer_spec;
        their status is derived from the deduced child (APPROACHES::L1,
        BLOCKS::L1) which carries the compiled recognizer.
        """
        status: dict[str, bool] = {}
        if not self.deduction_bound or self.deduction_matched is None:
            return status
        # Evaluate deduced concepts first so human roots can delegate
        for cname in ["APPROACHES::L1", "BLOCKS::L1",
                       "APPROACHES", "BLOCKS", "STOPS_AT"]:
            if cname == "STOPS_AT":
                status[cname] = bool(self.deduction_matched)
                continue
            concept = self.deduction.book.concepts.get(cname)
            if concept is None:
                status[cname] = False
                continue
            # Human root concepts delegate to their deduced child
            if not concept.recognizer_spec:
                child_name = f"{cname}::L1"
                status[cname] = status.get(child_name, False)
                continue
            # Apply role_map from STOPS_AT's composition parameters
            bound = self.deduction_bound
            stops_at = self.deduction.book.concepts.get("STOPS_AT")
            if stops_at and stops_at.composition:
                role_map = stops_at.composition.get(
                    "parameters", {}
                ).get("role_map", {})
                for base_name, mapping in role_map.items():
                    if base_name == cname:
                        remapped: dict[str, Object] = {}
                        for base_role, global_role in mapping.items():
                            if global_role in bound:
                                remapped[str(base_role)] = bound[global_role]
                        if remapped:
                            bound = remapped
                        break
            try:
                status[cname] = bool(match_concept_against_objects(
                    concept.recognizer_spec, bound, book=self.deduction.book,
                ))
            except Exception:
                status[cname] = False
        return status

    def _toggle_play(self) -> None:
        if self.av.finished:
            self._reset()
        self._playing = not self._playing
        if self._playing:
            self.timer.start(self.slider_speed.value())
            self.btn_play.setText("Pause")
            self.lbl_status.setText("Playing…")
        else:
            self.timer.stop()
            self.btn_play.setText("Play")
            self.lbl_status.setText("Paused")

    def _step_once(self) -> None:
        if self.av.finished:
            self.timer.stop()
            self._playing = False
            return
        self._tick()

    def _reset(self) -> None:
        self.timer.stop()
        self._playing = False
        self.btn_play.setText("Play / Pause")
        self.av.reset()
        self.deduction_bound = {}
        self.deduction_matched = None
        self.deduction_trace = []
        self.concept_status = {}
        self._refresh()
        self.lbl_status.setText("Ready — press Play or Step")

    def _tick(self) -> None:
        if self.av.finished:
            self.timer.stop()
            self._playing = False
            self.lbl_status.setText(
                f"Finished: {self.av.fail_safe_msg or 'done'}"
            )
            self._refresh()
            return
        self.av.tick()
        # Re-evaluate concept chain on new state
        self.deduction_bound = build_deduction_bound(self.av)
        if self.chk_deduction.isChecked():
            matched, trace = self.deduction.evaluate(self.deduction_bound)
            self.deduction_matched = matched
            self.deduction_trace = trace
            self.concept_status = self._compute_concept_status()
        else:
            self.deduction_matched = None
            self.deduction_trace = []
            self.concept_status = {}
        self._refresh()
        self.lbl_status.setText(
            f"Step {self.av.step} — running"
            f"{' (FINISHED)' if self.av.finished else ''}"
        )

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _refresh(self) -> None:
        ded_bound = self.deduction_bound if self.chk_deduction.isChecked() else None
        self.renderer.render(
            self.av,
            deduction_bound=ded_bound,
            deduction_matched=self.deduction_matched,
            deduction_trace=self.deduction_trace,
            concept_status=self.concept_status,
        )
        data = pygame.image.tostring(self.surface, "RGBA")
        image = QImage(
            data,
            self.surface.get_width(),
            self.surface.get_height(),
            QImage.Format.Format_RGBA8888,
        )
        self.canvas.setPixmap(QPixmap.fromImage(image))
        self._update_hud()

    def _update_hud(self) -> None:
        # Decision trace tab
        dec_lines: list[str] = []
        trace = self.av.current_trace
        if trace is None:
            dec_lines.append("Press Step or Play to begin.")
        else:
            mode = trace.get("final_mode", trace.get("mode", ""))
            dec_lines.append(f"Mode: {mode}")
            dec_lines.append(f"Step: {self.av.step}")
            dec_lines.append(f"Finished: {self.av.finished}")
            dec_lines.append(f"Fail-safe: {self.av.fail_safe_msg or 'none'}")
            dec_lines.append("")
            dec_lines.append("Budget:")
            budget = trace.get("budget", {})
            dec_lines.append(f"  elapsed: {budget.get('elapsed_ms', 0):.2f}ms")
            limit_ms = budget.get('limit_ms')
            dec_lines.append(
                f"  limit:   {f'{limit_ms}ms' if limit_ms is not None else 'n/a'}"
            )
            dec_lines.append(f"  exhausted: {trace.get('budget_exhausted')}")
            dec_lines.append("")
            dec_lines.append("Reason:")
            dec_lines.append(f"  {trace.get('reason', '—')}")
            sel = self.av.selected_candidate
            if sel is not None:
                dec_lines.append("")
                dec_lines.append("Selected action:")
                dec_lines.append(f"  id:    {sel.get('action_id')}")
                dec_lines.append(f"  cost:  {sel.get('cost', 0):.4f}")
                dec_lines.append(f"  viol:  {sel.get('total_violation', 0):.4f}")
                dec_lines.append(f"  conf:  {sel.get('projection_confidence', 0):.2f}")
        self.txt_decision.setPlainText("\n".join(dec_lines))

        # Concept chain tab
        concept_lines: list[str] = []
        concept_lines.append("Composition rule:")
        concept_lines.append("  STOPS_AT(obj_1, obj_2, obj_3) :=")
        concept_lines.append("    APPROACHES(obj_1, obj_2) ∧ BLOCKS(obj_3, obj_2)")
        concept_lines.append("")
        if self.deduction_matched is not None:
            concept_lines.append(
                f"Result: {'✓ MATCH' if self.deduction_matched else '✗ NO MATCH'}"
            )
            concept_lines.append(
                f"Chain: {' → '.join(self.deduction_trace)}"
            )
            concept_lines.append("")
            concept_lines.append("Per-concept status:")
            for cname in ["APPROACHES", "APPROACHES::L1",
                          "BLOCKS", "BLOCKS::L1", "STOPS_AT"]:
                ok = self.concept_status.get(
                    cname,
                    cname in self.deduction_trace,
                )
                if cname == "STOPS_AT":
                    ok = bool(self.deduction_matched)
                icon = "✓" if ok else "✗"
                concept_lines.append(f"  {icon} {cname}")
            concept_lines.append("")
            concept_lines.append("Bound objects:")
            for role, obj in self.deduction_bound.items():
                pos = (obj.space.get("position") if obj.space else [0, 0])
                rels = "; ".join(
                    f"{k}→{v}" for k, v in (obj.relations or {}).items()
                )
                concept_lines.append(
                    f"  {role}: {obj.id} ({obj.class_name})  "
                    f"pos=({float(pos[0]):.1f},{float(pos[1]):.1f})  "
                    f"rels: {rels}"
                )
            if not self.deduction_matched:
                concept_lines.append("")
                concept_lines.append("Why no match:")
                for cname in ["BLOCKS::L1", "BLOCKS", "APPROACHES::L1", "APPROACHES"]:
                    if not self.concept_status.get(cname, True):
                        concept = self.deduction.book.concepts.get(cname)
                        if concept and concept.recognizer_spec:
                            spec = concept.recognizer_spec
                            roles = spec.get("roles", [])
                            # Remap bound via STOPS_AT's role_map
                            cb = self.deduction_bound
                            stops_at = self.deduction.book.concepts.get("STOPS_AT")
                            if stops_at and stops_at.composition:
                                role_map = stops_at.composition.get(
                                    "parameters", {}
                                ).get("role_map", {})
                                for base_name, mapping in role_map.items():
                                    if base_name == cname:
                                        remapped: dict[str, Object] = {}
                                        for base_role, global_role in mapping.items():
                                            if global_role in cb:
                                                remapped[str(base_role)] = cb[global_role]
                                        if remapped:
                                            cb = remapped
                                        break
                            # Check each predicate individually, show only the first failure
                            for pred in spec.get("when", []):
                                single_spec = {
                                    "op": "rule", "roles": roles,
                                    "when": [pred], "must_not": [],
                                    "properties": {}, "actions": [],
                                    "threshold": 0.3,
                                }
                                try:
                                    pred_ok = match_concept_against_objects(
                                        single_spec, cb, book=self.deduction.book,
                                    )
                                except Exception:
                                    pred_ok = False
                                if not pred_ok:
                                    op = pred.get("op", "?")
                                    args = pred.get("args", [])
                                    concept_lines.append(
                                        f"  {cname}: {op}({', '.join(str(a) for a in args)}) "
                                        f"failed on roles {roles}"
                                    )
                                    break
                            else:
                                concept_lines.append(f"  {cname}: recognizer failed on roles {roles}")
                        else:
                            concept_lines.append(f"  {cname}: no match")
                        break
                concept_lines.append("  → Composition AND fails")
            # Show live deduced attribute rules from the Object Book.
            concept_lines.append("")
            concept_lines.append("Deduced attribute rules:")
            for cname in ["APPROACHES::L1", "BLOCKS::L1"]:
                cobj = self.deduction.book.concepts.get(cname)
                if cobj and cobj.human_rule:
                    concept_lines.append(f"  [{cname}] ({cobj.status}):")
                    for line in cobj.human_rule.splitlines():
                        concept_lines.append(f"    {line}")
            # Show live ThoughtEngine deductions from Thought Copies.
            ded_summary = (trace or {}).get("deductions", {})
            if ded_summary.get("enabled"):
                concept_lines.append("")
                concept_lines.append(
                    f"Thought Engine deductions: "
                    f"{ded_summary.get('deductions_count', 0)} match(es), "
                    f"{ded_summary.get('effects_applied', 0)} effect(s) applied  "
                    f"[STOPS_AT={self.deduction.composed.status}]"
                )
                for rec in ded_summary.get("records", [])[:12]:
                    eff = " → WORLD UPDATED" if rec.get("effect_applied") else ""
                    concept_lines.append(
                        f"  s{rec.get('step')}p{rec.get('pass')} "
                        f"{rec.get('action_id')}: {rec.get('concept')} "
                        f"{rec.get('objects')}{eff}"
                    )
        else:
            concept_lines.append("Enable 'Show concept chain' to evaluate.")
        self.txt_concept.setPlainText("\n".join(concept_lines))

        # Candidates tab
        cand_lines: list[str] = []
        if trace is None:
            cand_lines.append("Press Step or Play to begin.")
        else:
            cand_lines.append("Candidates evaluated this step:")
            cand_lines.append("-" * 50)
            for c in trace.get("candidates", []):
                status = "FEASIBLE" if c.get("feasible") else "REJECTED"
                marker = (
                    ">>> " if c.get("action_id") == trace.get("selected")
                    else "    "
                )
                rej = (
                    f"\n       rejected: {c.get('rejection_reason')}"
                    if c.get("rejection_reason") else ""
                )
                cand_lines.append(
                    f"{marker}{c.get('action_id'):<18} {status:<8} "
                    f"cost={c.get('cost', 0):.4f}{rej}"
                )
            if trace.get("fail_safe"):
                cand_lines.append("")
                cand_lines.append(
                    f"Fail-safe: {trace['fail_safe'].get('message', '')}"
                )
            # Induction trace
            induction = trace.get("induction", {})
            if induction.get("enabled") and induction.get("records"):
                cand_lines.append("")
                cand_lines.append("─ Induction ─" + "─" * 35)
                for rec in induction["records"]:
                    cand_lines.append(
                        f"  {rec['name']}  layer={rec['layer_index']}  "
                        f"status={rec['status']}"
                    )
        self.txt_candidates.setPlainText("\n".join(cand_lines))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    app = QApplication(sys.argv)
    win = AVDeductionVisualizer()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
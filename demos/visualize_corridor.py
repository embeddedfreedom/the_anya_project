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
"""Corridor pipeline visualiser -- PySide6 + pygame.

Visualises the end-to-end corridor demo live: reception -> ObjectBook labels
-> tracker ids -> ThoughtEngine decision -> action applied -> next frame.

No core files are touched. PySide6 and pygame are optional GUI dependencies;
the headless demo and integration tests stay standard-library only.

Run:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/visualize_corridor.py
"""

from __future__ import annotations

import argparse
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
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demos.corridor_pipeline_demo import (
    COLLISION_MARGIN,
    CRUISE_SPEED,
    DESTINATION_X,
    LIGHT_STOP_ZONE,
    SCENARIO_DESCRIPTIONS,
    SCENARIO_NAMES,
    TIME_STEP,
    CorridorScenario,
    CorridorStepRecord,
)

# ---------------------------------------------------------------------------
# Layout and colours
# ---------------------------------------------------------------------------

CANVAS_W = 1160
SCENE_H = 470
HUD_H = 118
CANVAS_H = SCENE_H + HUD_H + 20
ROAD_LEFT = 54
ROAD_RIGHT = CANVAS_W - 54
X_SCALE = (ROAD_RIGHT - ROAD_LEFT) / DESTINATION_X
Y_SCALE = X_SCALE
LANE_Y = 326
ROAD_HALF_SINGLE_M = 3.0
ROAD_HALF_MULTI_M = 4.5
CROSS_STREET_TOP = 48
CROSS_STREET_BOTTOM = SCENE_H - 20
# The intersection cross vehicle starts well below the ego lane, so the
# intersection view uses a vertical range that includes y=-20m..+16m.
INTERSECTION_Y_MIN = -20.0
INTERSECTION_Y_MAX = 16.0

STEP_DELAY_MS = 600

COL_BG = (14, 22, 27)
COL_ROAD = (58, 61, 72)
COL_ROAD_EDGE = (95, 99, 112)
COL_LANE = (225, 225, 230)
COL_DEST = (150, 230, 160)
COL_EGO = (64, 132, 255)
COL_EGO_SHAD = (30, 62, 128)
COL_LEAD = (140, 146, 158)
COL_LEAD_SHAD = (76, 80, 90)
COL_CROSS = (176, 124, 236)
COL_CROSS_SHAD = (92, 62, 128)
COL_BLOCKER = (230, 142, 66)
COL_BLOCKER_SHAD = (122, 72, 32)
COL_ROAD_CROSS = (48, 51, 61)
COL_RISK = (255, 70, 70)
COL_SIGNAL_RED = (255, 72, 72)
COL_SIGNAL_YELLOW = (255, 205, 60)
COL_SIGNAL_GREEN = (72, 240, 110)
COL_SIGNAL_OFF = (48, 50, 58)
COL_UNKNOWN = (235, 190, 70)
COL_UNKNOWN_FILL = (88, 76, 40)
COL_PATH = (255, 220, 120)
COL_PATH_DIM = (180, 154, 86)
COL_HUD_BG = (18, 20, 30, 228)
COL_HUD_TEXT = (238, 240, 252)
COL_HUD_GOOD = (130, 250, 130)
COL_HUD_BAD = (255, 125, 125)
COL_HUD_WARN = (255, 215, 105)
COL_HUD_DIM = (165, 168, 184)


class CorridorVisualizer(QMainWindow):
    def __init__(self, scenario: str = "baseline") -> None:
        super().__init__()
        if scenario not in SCENARIO_NAMES:
            raise ValueError(
                f"unknown corridor scenario {scenario!r}; choose from "
                f"{SCENARIO_NAMES}"
            )
        self.setWindowTitle("ANYA — Corridor End-to-End Pipeline Visualiser")
        self.resize(1560, 860)

        self.scenario_name = scenario
        self.scenario = CorridorScenario(scenario=self.scenario_name)
        self.current_record: CorridorStepRecord | None = None
        self.path: list[tuple[float, float]] = []
        self._playing = False
        self.view_lane_y = float(LANE_Y)
        self.view_y_scale = float(Y_SCALE)

        # ---- UI layout ----
        central = QWidget()
        self.setCentralWidget(central)
        main = QHBoxLayout(central)

        self.canvas = QLabel()
        self.canvas.setFixedSize(CANVAS_W, CANVAS_H)
        self.canvas.setStyleSheet(
            "background-color: #0e161b; border: 2px solid #30323c;"
        )
        main.addWidget(self.canvas, stretch=2)

        right = QVBoxLayout()
        main.addLayout(right, stretch=1)

        ctrl = QGroupBox("Controls")
        ctrl_layout = QVBoxLayout(ctrl)
        ctrl_layout.addWidget(QLabel("Scenario:"))
        self.combo_scenario = QComboBox()
        for name in SCENARIO_NAMES:
            self.combo_scenario.addItem(
                f"{name} — {SCENARIO_DESCRIPTIONS[name]}", name
            )
        scenario_index = self.combo_scenario.findData(self.scenario_name)
        if scenario_index >= 0:
            self.combo_scenario.setCurrentIndex(scenario_index)
        self.combo_scenario.currentIndexChanged.connect(self._scenario_changed)
        ctrl_layout.addWidget(self.combo_scenario)
        self.btn_step = QPushButton("Step Once")
        self.btn_step.clicked.connect(self._step_once)
        self.btn_play = QPushButton("Play / Pause")
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_reset = QPushButton("Reset")
        self.btn_reset.clicked.connect(self._reset)
        self.chk_overlay = QCheckBox("Show next-step overlay")
        self.chk_overlay.setChecked(True)
        self.chk_overlay.stateChanged.connect(self._overlay_changed)
        self.slider_speed = QSlider(Qt.Horizontal)
        self.slider_speed.setRange(50, 2000)
        self.slider_speed.setValue(STEP_DELAY_MS)
        self.slider_speed.valueChanged.connect(self._set_speed)
        for widget in (
            self.btn_step,
            self.btn_play,
            self.btn_reset,
            self.chk_overlay,
        ):
            ctrl_layout.addWidget(widget)
        ctrl_layout.addWidget(QLabel("Step delay (ms):"))
        ctrl_layout.addWidget(self.slider_speed)
        right.addWidget(ctrl)

        hud = QGroupBox("Pipeline HUD")
        hud_layout = QVBoxLayout(hud)
        self.lbl_frame = QLabel("Frame: —")
        self.lbl_light = QLabel("Signal: —")
        self.lbl_ego = QLabel("Ego: —")
        self.lbl_lead = QLabel("Lead: —")
        self.lbl_action = QLabel("Selected: —")
        self.lbl_reason = QLabel("Reason: —")
        self.lbl_reason.setWordWrap(True)
        self.lbl_cost = QLabel("Cost: —")
        self.lbl_mode = QLabel("Mode: —")
        self.lbl_unknown = QLabel("Unknowns: —")
        self.lbl_budget = QLabel("Budget: —")
        for widget in (
            self.lbl_frame,
            self.lbl_light,
            self.lbl_ego,
            self.lbl_lead,
            self.lbl_action,
            self.lbl_reason,
            self.lbl_cost,
            self.lbl_mode,
            self.lbl_unknown,
            self.lbl_budget,
        ):
            hud_layout.addWidget(widget)

        hud_layout.addWidget(QLabel("ObjectBook classifications"))
        self.txt_perception = QTextEdit()
        self.txt_perception.setReadOnly(True)
        self.txt_perception.setMaximumHeight(150)
        self.txt_perception.setStyleSheet(
            "QTextEdit { background: #171b28; color: #e0e3f5; "
            "font-family: monospace; font-size: 12px; }"
        )
        hud_layout.addWidget(self.txt_perception)

        hud_layout.addWidget(QLabel("Candidates evaluated"))
        self.txt_candidates = QTextEdit()
        self.txt_candidates.setReadOnly(True)
        self.txt_candidates.setMaximumHeight(190)
        self.txt_candidates.setStyleSheet(
            "QTextEdit { background: #171b28; color: #e0e3f5; "
            "font-family: monospace; font-size: 12px; }"
        )
        hud_layout.addWidget(self.txt_candidates)
        right.addWidget(hud)

        self.lbl_status = QLabel("Ready — press Play or Step")
        self.lbl_status.setStyleSheet("color: #aab; font-style: italic;")
        right.addWidget(self.lbl_status)
        right.addStretch()

        # ---- Off-screen pygame surface ----
        pygame.init()
        self.surface = pygame.Surface((CANVAS_W, CANVAS_H))
        self.font = self._make_font(16)
        self.font_big = self._make_font(23, bold=True)
        self.font_small = self._make_font(12)
        self.font_tiny = self._make_font(11)

        self.timer = QTimer()
        self.timer.timeout.connect(self._tick)

        self._reset()

    @staticmethod
    def _make_font(size: int, bold: bool = False) -> pygame.font.Font:
        try:
            return pygame.font.SysFont("monospace", size, bold=bold)
        except Exception:
            return pygame.font.Font(None, size)

    # ------------------------------------------------------------------
    # Controls
    # ------------------------------------------------------------------
    def _set_speed(self, value: int) -> None:
        if self._playing:
            self.timer.stop()
            self.timer.start(value)

    def _overlay_changed(self) -> None:
        self._render()
        self._update_hud(self.current_record)

    def _scenario_changed(self, *_args: Any) -> None:
        name = self.combo_scenario.currentData()
        if not name or name == self.scenario_name:
            return
        self.scenario_name = str(name)
        self._reset()

    def _finish_status(self) -> str:
        reason = self.scenario.finished_reason
        if reason == "destination":
            return "Finished — destination reached (press Play to replay)"
        if reason == "fail_safe":
            return "Finished — fail-safe invoked (press Play to replay)"
        return "Finished — press Play to replay or Reset"

    def _toggle_play(self) -> None:
        if self.scenario.finished:
            self._reset()
        self._playing = not self._playing
        if self._playing:
            self.timer.start(self.slider_speed.value())
            self.lbl_status.setText(
                f"Playing — {self.scenario.name}"
            )
        else:
            self.timer.stop()
            self.lbl_status.setText("Paused")

    def _step_once(self) -> None:
        if self.scenario.finished:
            self.timer.stop()
            self._playing = False
            self.lbl_status.setText(self._finish_status())
            return
        self._tick()

    def _reset(self) -> None:
        self.timer.stop()
        self._playing = False
        self.btn_play.setText("Play / Pause")
        self.scenario = CorridorScenario(scenario=self.scenario_name)
        self.view_lane_y, self.view_y_scale = self._view_mapping()
        self.setWindowTitle(
            f"ANYA — Corridor Pipeline: {self.scenario.name}"
        )
        self.current_record = None
        self.path = []
        record = self.scenario.step()  # show tick 0 ready to play
        if record is not None:
            self.current_record = record
            self.path.append(record.ego_before)
        self._render()
        self._update_hud(self.current_record)
        if self.scenario.finished:
            self.lbl_status.setText(self._finish_status())
        else:
            self.lbl_status.setText("Ready — press Play or Step")

    def _tick(self) -> None:
        if self.scenario.finished:
            self.timer.stop()
            self._playing = False
            self.lbl_status.setText(self._finish_status())
            return
        record = self.scenario.step()
        if record is None:
            return
        self.current_record = record
        self.path.append(record.ego_before)
        self._render()
        self._update_hud(record)
        if self.scenario.finished:
            self.timer.stop()
            self._playing = False
            self.lbl_status.setText(self._finish_status())
        else:
            self.lbl_status.setText(
                f"Running {self.scenario.name} — tick {record.tick + 1} "
                f"(cap {self.scenario.max_ticks})"
            )

    # ------------------------------------------------------------------
    # Coordinate and drawing helpers
    # ------------------------------------------------------------------
    def _view_mapping(self) -> tuple[float, float]:
        """Return (lane_y, y_scale) for the current scenario.

        The intersection scenario needs extra room below the ego lane so the
        approaching cross vehicle is visible from tick 0.
        """
        if self.scenario.spec.intersection_x is None:
            return float(LANE_Y), float(Y_SCALE)
        span = INTERSECTION_Y_MAX - INTERSECTION_Y_MIN
        scale = (CROSS_STREET_BOTTOM - CROSS_STREET_TOP) / span
        lane_y = CROSS_STREET_TOP + INTERSECTION_Y_MAX * scale
        return lane_y, scale

    def _px(self, x: float) -> int:
        return int(round(ROAD_LEFT + x * X_SCALE))

    def _py(self, y: float) -> int:
        return int(round(self.view_lane_y - y * self.view_y_scale))

    def _role_object(
        self, record: CorridorStepRecord | None, role: str
    ) -> Any:
        if record is None:
            return None
        oid = record.tracked_ids.get(role)
        if oid is None:
            return None
        return record.objects_before.get(oid)

    def _signal_objects(
        self, record: CorridorStepRecord | None
    ) -> list[tuple[str, Any]]:
        if record is None:
            return []
        signals: list[tuple[str, Any]] = []
        for role in sorted(record.tracked_ids):
            obj = self._role_object(record, role)
            if obj is not None and obj.class_name == "signal":
                signals.append((role, obj))
        signals.sort(
            key=lambda item: (
                self._signal_control(item[1]) == "cross",
                item[0],
            )
        )
        return signals

    @staticmethod
    def _signal_control(obj: Any) -> str:
        return str(obj.domain_state.get("controls", "ego"))

    @staticmethod
    def _signal_state(obj: Any) -> str:
        return str(obj.domain_state.get("state", "red"))

    def _signal_summary(self, record: CorridorStepRecord | None) -> str:
        signals = self._signal_objects(record)
        if not signals:
            return "none"
        return ", ".join(
            f"{role}={self._signal_state(obj)}" for role, obj in signals
        )

    def _draw_label(
        self,
        surface: pygame.Surface,
        text: str,
        center_x: int,
        top: int,
        colour: tuple[int, int, int],
        font: pygame.font.Font | None = None,
    ) -> None:
        use_font = font or self.font_small
        rendered = use_font.render(text, True, colour)
        width, height = rendered.get_size()
        x = max(6, min(surface.get_width() - width - 6, center_x - width // 2))
        y = max(4, min(SCENE_H - height - 4, top))
        backdrop = pygame.Surface((width + 8, height + 4), pygame.SRCALPHA)
        backdrop.fill((10, 12, 18, 190))
        surface.blit(backdrop, (x - 4, y - 2))
        surface.blit(rendered, (x, y))

    @staticmethod
    def _collision_risk(record: CorridorStepRecord) -> bool:
        for candidate in record.trace.get("candidates", []) or []:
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
        fail_safe = record.trace.get("fail_safe") or {}
        return bool(fail_safe.get("invoked"))

    def _draw_vehicle(
        self,
        s: pygame.Surface,
        role: str,
        obj: Any,
        is_ego: bool,
    ) -> None:
        if obj is None or obj.space is None:
            return
        ox = float(obj.space["position"][0])
        oy = float(obj.space["position"][1])
        px, py = self._px(ox), self._py(oy)
        if is_ego:
            body, shadow = COL_EGO, COL_EGO_SHAD
        elif role == "lead":
            body, shadow = COL_LEAD, COL_LEAD_SHAD
        elif role in ("blocker", "obstacle"):
            body, shadow = COL_BLOCKER, COL_BLOCKER_SHAD
        else:
            body, shadow = COL_CROSS, COL_CROSS_SHAD
        velocity = (0.0, 0.0)
        if obj.kinematics is not None:
            velocity = obj.kinematics.get("velocity", (0.0, 0.0))
        vx, vy = float(velocity[0]), float(velocity[1])
        speed = (vx * vx + vy * vy) ** 0.5

        # Draw the car on a small surface, then rotate it to face its
        # direction of travel. Without this, cross traffic appears to slide
        # sideways because the body is always drawn horizontally.
        car = pygame.Surface((56, 36), pygame.SRCALPHA)
        pygame.draw.rect(
            car, shadow, (6, 7, 50, 28), border_radius=7
        )
        pygame.draw.rect(car, body, (2, 3, 50, 28), border_radius=7)
        pygame.draw.rect(
            car, (214, 218, 228), (11, 0, 32, 8), border_radius=4
        )
        pygame.draw.circle(car, (25, 27, 34), (12, 30), 5)
        pygame.draw.circle(car, (25, 27, 34), (42, 30), 5)
        if speed > 0.1:
            angle = math.degrees(math.atan2(vy, vx))
            if abs(angle) > 0.1:
                car = pygame.transform.rotate(car, angle)
        car_rect = car.get_rect(center=(px, py))
        s.blit(car, car_rect)
        if speed > 0.1:
            arrow_len = min(46, max(14, int(speed * 4)))
            ux, uy = vx / speed, -vy / speed
            start = (px + ux * 25, py + uy * 25)
            end = (px + ux * (25 + arrow_len), py + uy * (25 + arrow_len))
            pygame.draw.line(s, (245, 248, 255), start, end, 2)
            perp = (-uy, ux)
            tip = (
                end[0] + ux * 5,
                end[1] + uy * 5,
            )
            left = (
                end[0] - ux * 2 + perp[0] * 4,
                end[1] - uy * 2 + perp[1] * 4,
            )
            right = (
                end[0] - ux * 2 - perp[0] * 4,
                end[1] - uy * 2 - perp[1] * 4,
            )
            pygame.draw.polygon(s, (245, 248, 255), [tip, left, right])
        label = (
            f"{role}  {obj.id}  {obj.class_name} "
            f"{obj.recognition_confidence:.2f}"
        )
        if is_ego:
            self._draw_label(
                s, label, px, py + 24, COL_HUD_TEXT, self.font_small
            )
        else:
            self._draw_label(
                s, label, px, py - 45, COL_HUD_TEXT, self.font_small
            )

    def _draw_unknown(self, s: pygame.Surface, role: str, obj: Any) -> None:
        if obj is None or obj.space is None:
            return
        dx = float(obj.space["position"][0])
        dy = float(obj.space["position"][1])
        px, py = self._px(dx), self._py(dy)
        size = 15
        points = [
            (px, py - size),
            (px + size, py),
            (px, py + size),
            (px - size, py),
        ]
        pygame.draw.polygon(s, COL_UNKNOWN_FILL, points)
        pygame.draw.polygon(s, COL_UNKNOWN, points, 2)
        question = self.font_big.render("?", True, COL_UNKNOWN)
        s.blit(
            question,
            (
                px - question.get_width() // 2,
                py - question.get_height() // 2 - 2,
            ),
        )
        self._draw_label(
            s,
            f"UNKNOWN  {role}  state={obj.state}  {obj.id}",
            px,
            py - size - 26,
            COL_UNKNOWN,
            self.font_small,
        )
        self._draw_label(
            s,
            "recorded in UnknownBucket",
            px,
            py + size + 6,
            COL_HUD_DIM,
            self.font_tiny,
        )

    def _draw_scene(self, record: CorridorStepRecord | None) -> None:
        s = self.surface
        s.fill(COL_BG)

        spec = self.scenario.spec
        has_two_lanes = bool(spec.lane_ys and len(spec.lane_ys) > 1)
        road_half = ROAD_HALF_MULTI_M if has_two_lanes else ROAD_HALF_SINGLE_M
        road_top = self._py(road_half)
        road_bottom = self._py(-road_half)

        # Perpendicular cross street first, then the main corridor over it.
        if spec.intersection_x is not None:
            intersection_x = float(spec.intersection_x)
            cross_px = self._px(intersection_x)
            half_cross = int(round(3.0 * X_SCALE))
            pygame.draw.rect(
                s,
                COL_ROAD_CROSS,
                pygame.Rect(
                    cross_px - half_cross,
                    CROSS_STREET_TOP,
                    half_cross * 2,
                    CROSS_STREET_BOTTOM - CROSS_STREET_TOP,
                ),
            )
            for edge_x in (cross_px - half_cross, cross_px + half_cross):
                pygame.draw.line(
                    s,
                    COL_ROAD_EDGE,
                    (edge_x, CROSS_STREET_TOP),
                    (edge_x, CROSS_STREET_BOTTOM),
                    2,
                )

            # Dashed centre line on the cross street outside the main road.
            cross_dash = max(5, int(0.9 * self.view_y_scale))
            cross_gap = max(5, int(0.9 * self.view_y_scale))
            for seg_top, seg_bottom in (
                (CROSS_STREET_TOP, road_top - 2),
                (road_bottom + 2, CROSS_STREET_BOTTOM),
            ):
                y = seg_top
                while y < seg_bottom:
                    pygame.draw.line(
                        s,
                        COL_LANE,
                        (cross_px, y),
                        (cross_px, min(y + cross_dash, seg_bottom)),
                        2,
                    )
                    y += cross_dash + cross_gap

            # Crosswalk stripes on both approaches to the intersection.
            stripe_y = (road_top - 18, road_bottom + 6)
            for y in stripe_y:
                for stripe_x in range(
                    cross_px - half_cross + 5,
                    cross_px + half_cross - 4,
                    9,
                ):
                    pygame.draw.rect(
                        s, (170, 174, 188), (stripe_x, y, 5, 12)
                    )

            # Labels above the main road, to the right of the cross street.
            label_x = cross_px + half_cross + 10
            inter_label = self.font_small.render(
                f"INTERSECTION x={intersection_x:.0f}m", True, COL_HUD_TEXT
            )
            s.blit(inter_label, (label_x, road_top - 44))
            cross_label = self.font_tiny.render(
                "CROSS STREET", True, COL_HUD_DIM
            )
            s.blit(cross_label, (label_x, road_top - 24))

        pygame.draw.rect(
            s,
            COL_ROAD,
            pygame.Rect(
                ROAD_LEFT,
                road_top,
                ROAD_RIGHT - ROAD_LEFT,
                road_bottom - road_top,
            ),
        )
        pygame.draw.line(
            s, COL_ROAD_EDGE, (ROAD_LEFT, road_top), (ROAD_RIGHT, road_top), 2
        )
        pygame.draw.line(
            s,
            COL_ROAD_EDGE,
            (ROAD_LEFT, road_bottom),
            (ROAD_RIGHT, road_bottom),
            2,
        )

        # Distance markers and destination.
        for metre in range(0, int(DESTINATION_X) + 1, 10):
            px = self._px(float(metre))
            pygame.draw.line(
                s, (42, 45, 54), (px, road_top), (px, road_bottom), 1
            )
            label = self.font_tiny.render(f"{metre}m", True, COL_HUD_DIM)
            s.blit(label, (px - label.get_width() // 2, road_bottom + 6))

        dest_px = self._px(DESTINATION_X)
        pygame.draw.line(
            s,
            COL_DEST,
            (dest_px, road_top - 8),
            (dest_px, road_bottom + 8),
            3,
        )
        dest_label = self.font_small.render("DESTINATION", True, COL_DEST)
        s.blit(dest_label, (dest_px - dest_label.get_width() + 10, road_top - 26))

        # Lane markings: dashed line at each lane centre (or divider for 2 lanes).
        dash_px = max(4, int(2.0 * X_SCALE))
        gap_px = max(4, int(2.0 * X_SCALE))
        lane_mark_ys: list[float]
        if spec.lane_ys and len(spec.lane_ys) >= 2:
            lanes = sorted(float(y) for y in spec.lane_ys)
            lane_mark_ys = [
                (lanes[index] + lanes[index + 1]) / 2.0
                for index in range(len(lanes) - 1)
            ]
            lane_mark_ys.append(lanes[0] - 1.25)
            lane_mark_ys.append(lanes[-1] + 1.25)
        else:
            lane_mark_ys = [0.0]
        for mark_y in lane_mark_ys:
            y_px = self._py(mark_y)
            x = ROAD_LEFT
            while x < ROAD_RIGHT:
                pygame.draw.line(
                    s,
                    COL_LANE,
                    (x, y_px),
                    (min(x + dash_px, ROAD_RIGHT), y_px),
                    2,
                )
                x += dash_px + gap_px

        if record is None:
            self._draw_label(
                s,
                "No frame yet — press Step",
                CANVAS_W // 2,
                SCENE_H // 2,
                COL_HUD_TEXT,
                self.font,
            )
            return

        signal_objects = self._signal_objects(record)
        ego = self._role_object(record, "ego")
        lead = self._role_object(record, "lead")

        # Signal stop zones. Ego-facing signals tint the main road; the
        # cross-traffic signal tints the cross-street approach below the
        # intersection. The red cross light is intentionally ignored by the
        # red-light-running cross vehicle.
        for role, signal in signal_objects:
            if signal.space is None:
                continue
            signal_x = float(signal.space["position"][0])
            signal_state = self._signal_state(signal)
            controls = self._signal_control(signal)
            zone_colour = (
                COL_SIGNAL_RED if signal_state == "red" else COL_SIGNAL_GREEN
            )
            if controls == "cross":
                cross_px = self._px(signal_x)
                half_cross = int(round(3.0 * X_SCALE))
                zone_height = max(
                    12, int(LIGHT_STOP_ZONE * self.view_y_scale)
                )
                zone_top = road_bottom
                zone = pygame.Surface(
                    (half_cross * 2, zone_height), pygame.SRCALPHA
                )
                zone.fill((*zone_colour, 44))
                s.blit(zone, (cross_px - half_cross, zone_top))
                pygame.draw.rect(
                    s,
                    (*zone_colour, 160),
                    pygame.Rect(
                        cross_px - half_cross,
                        zone_top,
                        half_cross * 2,
                        zone_height,
                    ),
                    1,
                )
                zone_text = self.font_tiny.render(
                    f"cross stop line ({signal_state})", True, zone_colour
                )
                s.blit(
                    zone_text,
                    (
                        cross_px - half_cross + 4,
                        zone_top + zone_height - 18,
                    ),
                )
                continue
            zone_left = self._px(signal_x - LIGHT_STOP_ZONE)
            zone_right = self._px(signal_x + LIGHT_STOP_ZONE)
            zone = pygame.Surface(
                (max(1, zone_right - zone_left), road_bottom - road_top),
                pygame.SRCALPHA,
            )
            zone.fill((*zone_colour, 38))
            s.blit(zone, (zone_left, road_top))
            pygame.draw.rect(
                s,
                (*zone_colour, 150),
                pygame.Rect(
                    zone_left,
                    road_top,
                    zone_right - zone_left,
                    road_bottom - road_top,
                ),
                1,
            )
            zone_text = self.font_tiny.render(
                f"stop zone ({signal_state})", True, zone_colour
            )
            s.blit(
                zone_text,
                (zone_left, road_bottom + 20),
            )

        # Ego path trail.
        for pos in self.path:
            px = self._px(float(pos[0]))
            py = self._py(float(pos[1]))
            pygame.draw.circle(s, COL_PATH_DIM, (px, py), 3)

        # Collision margin around ego (red when a collision rejection exists).
        if ego is not None and ego.space is not None:
            ego_pos = _obj_position(ego)
            ego_x, ego_y = ego_pos if ego_pos is not None else (0.0, 0.0)
            radius = max(
                6,
                int(COLLISION_MARGIN * min(X_SCALE, self.view_y_scale)),
            )
            cx, cy = self._px(ego_x), self._py(ego_y)
            risk = self._collision_risk(record)
            fill_col = COL_RISK if risk else (255, 120, 120)
            glow = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
            pygame.draw.circle(
                glow, (*fill_col, 50 if risk else 28), (radius, radius), radius
            )
            pygame.draw.circle(
                glow,
                (*fill_col, 230 if risk else 140),
                (radius, radius),
                radius,
                2 if risk else 1,
            )
            s.blit(glow, (cx - radius, cy - radius))
            if risk:
                self._draw_label(
                    s,
                    "COLLISION RISK",
                    cx,
                    cy - radius - 22,
                    COL_RISK,
                    self.font_small,
                )

        # Unknown objects (debris in baseline, any unrecognised object).
        for role in record.tracked_ids:
            obj = self._role_object(record, role)
            if obj is not None and obj.state == "UNKNOWN":
                self._draw_unknown(s, role, obj)

        # Signal heads (roadside pole above each signal position).
        for role, signal in signal_objects:
            if signal.space is None:
                continue
            signal_x = float(signal.space["position"][0])
            signal_y = float(signal.space["position"][1])
            state = self._signal_state(signal)
            px = self._px(signal_x)
            base_y = road_top if signal_y >= 0.0 else road_bottom
            housing_top = base_y - 118
            pygame.draw.line(
                s,
                (120, 124, 136),
                (px, base_y),
                (px, housing_top + 66),
                4,
            )
            housing = pygame.Rect(px - 13, housing_top, 26, 68)
            pygame.draw.rect(s, (32, 34, 42), housing, border_radius=6)
            pygame.draw.rect(s, (105, 108, 120), housing, 2, border_radius=6)
            lights = (
                ("red", COL_SIGNAL_RED, housing_top + 13),
                ("yellow", COL_SIGNAL_YELLOW, housing_top + 34),
                ("green", COL_SIGNAL_GREEN, housing_top + 55),
            )
            for name, colour, cy in lights:
                active = name == state
                pygame.draw.circle(
                    s,
                    colour if active else COL_SIGNAL_OFF,
                    (px, cy),
                    8 if active else 7,
                )
                if active:
                    glow = pygame.Surface((34, 34), pygame.SRCALPHA)
                    pygame.draw.circle(glow, (*colour, 70), (17, 17), 15)
                    s.blit(glow, (px - 17, cy - 17))
            self._draw_label(
                s,
                f"{role}: {state}",
                px,
                housing_top - 26,
                COL_HUD_TEXT,
                self.font_small,
            )

        # Vehicles: lead / cross traffic / blockers, then ego on top.
        for role in sorted(record.tracked_ids):
            if role == "ego":
                continue
            obj = self._role_object(record, role)
            if obj is None or obj.state == "UNKNOWN":
                continue
            if obj.class_name == "vehicle":
                self._draw_vehicle(s, role, obj, False)
        self._draw_vehicle(s, "ego", ego, True)

        # Next-step overlay: selected ego action plus constant-velocity lead.
        if self.chk_overlay.isChecked():
            if ego is not None and ego.space is not None:
                ego_pos = _obj_position(ego) or (0.0, 0.0)
                ego_x, ego_y = ego_pos
                ego_speed = 0.0
                if ego.kinematics is not None:
                    ego_speed = float(
                        ego.kinematics.get("velocity", (0.0, 0.0))[0]
                    )
                if ego_speed <= 1e-9:
                    ego_speed = CRUISE_SPEED
                schema = record.selected_schema
                if schema in ("move", "change_lane"):
                    next_x = ego_x + ego_speed * TIME_STEP
                    next_y = ego_y
                    if schema == "change_lane" and record.selected_action:
                        target = record.selected_action.get("target_y")
                        if target is not None:
                            next_y = float(target)
                    nx, ny = self._px(next_x), self._py(next_y)
                    ghost = pygame.Surface((24, 24), pygame.SRCALPHA)
                    pygame.draw.circle(
                        ghost, (*COL_EGO, 100), (12, 12), 11
                    )
                    pygame.draw.circle(
                        ghost, (180, 210, 255, 190), (12, 12), 11, 1
                    )
                    s.blit(ghost, (nx - 12, ny - 12))
                    if schema == "change_lane":
                        overlay_text = (
                            f"selected change_lane: y={next_y:.2f}m "
                            f"(+{ego_speed * TIME_STEP:.2f}m x)"
                        )
                    else:
                        overlay_text = (
                            f"selected move: +{ego_speed * TIME_STEP:.2f}m "
                            "next tick"
                        )
                    self._draw_label(
                        s,
                        overlay_text,
                        nx,
                        ny - 32,
                        COL_PATH,
                        self.font_tiny,
                    )
                else:
                    self._draw_label(
                        s,
                        "selected stop: hold position",
                        self._px(ego_x),
                        self._py(ego_y) + 44,
                        COL_HUD_WARN,
                        self.font_tiny,
                    )

            if lead is not None and lead.space is not None:
                lead_pos = _obj_position(lead) or (0.0, 0.0)
                lead_vx = 0.0
                lead_vy = 0.0
                if lead.kinematics is not None:
                    lead_vel = lead.kinematics.get("velocity", (0.0, 0.0))
                    lead_vx = float(lead_vel[0])
                    lead_vy = float(lead_vel[1])
                if (lead_vx * lead_vx + lead_vy * lead_vy) ** 0.5 > 1e-9:
                    next_x = lead_pos[0] + lead_vx * TIME_STEP
                    next_y = lead_pos[1] + lead_vy * TIME_STEP
                    nx, ny = self._px(next_x), self._py(next_y)
                    ghost = pygame.Surface((20, 20), pygame.SRCALPHA)
                    pygame.draw.circle(
                        ghost, (*COL_LEAD, 95), (10, 10), 9
                    )
                    pygame.draw.circle(
                        ghost, (210, 214, 224, 160), (10, 10), 9, 1
                    )
                    s.blit(ghost, (nx - 10, ny - 10))
                    prediction = _lead_prediction(record)
                    if prediction:
                        pred_text = (
                            f"lead pred: {prediction.get('schema', '?')} "
                            f"({prediction.get('basis', '?')} "
                            f"{float(prediction.get('confidence', 0.0)):.2f})"
                        )
                    else:
                        pred_text = "lead pred: constant velocity"
                    self._draw_label(
                        s,
                        pred_text,
                        nx,
                        self._py(next_y) + 46,
                        COL_HUD_DIM,
                        self.font_tiny,
                    )

    def _draw_canvas_hud(self, record: CorridorStepRecord | None) -> None:
        s = self.surface
        hud_top = SCENE_H + 10
        hud = pygame.Surface((CANVAS_W, HUD_H), pygame.SRCALPHA)
        hud.fill(COL_HUD_BG)
        pygame.draw.rect(hud, (90, 94, 116), (0, 0, CANVAS_W, HUD_H), 2)

        title = self.font_big.render(
            f"ANYA — Corridor: {self.scenario.name}", True, COL_HUD_TEXT
        )
        hud.blit(title, (12, 6))
        if self.scenario.finished:
            finish = self.font_small.render(
                f"FINISHED: {self.scenario.finished_reason}", True, COL_DEST
            )
            hud.blit(finish, (CANVAS_W - finish.get_width() - 14, 16))

        if record is None:
            idle = self.font.render(
                "Press Step or Play to run the loop.", True, COL_HUD_DIM
            )
            hud.blit(idle, (12, 46))
        else:
            trace = record.trace
            mode = trace.get("final_mode", trace.get("mode", ""))
            light_text = self._signal_summary(record)
            lead_text = (
                f"{record.lead_before[0]:.2f}m"
                if record.lead_before is not None
                else "-"
            )
            line1 = self.font_small.render(
                f"Tick {record.tick:03d}  t={record.frame_timestamp:.1f}s  "
                f"signals={light_text}  "
                f"ego=({record.ego_before[0]:.2f}, {record.ego_before[1]:.2f})m  "
                f"speed={record.ego_speed_after:.1f}m/s  "
                f"lead_x={lead_text}  mode={mode}",
                True,
                COL_HUD_TEXT,
            )
            hud.blit(line1, (12, 42))
            selected = record.selected_record
            if selected is not None:
                action_txt = (
                    f"SELECTED: {selected.get('action_id')}  "
                    f"cost={float(selected.get('cost', 0.0)):.4f}"
                )
                action_col = COL_HUD_GOOD
            else:
                fail_msg = (trace.get("fail_safe") or {}).get(
                    "message", "no feasible action"
                )
                action_txt = f"FAIL-SAFE: {fail_msg}"
                action_col = COL_HUD_BAD
            line2 = self.font.render(action_txt, True, action_col)
            hud.blit(line2, (12, 66))

            budget_ms = trace.get("budget", {}).get("elapsed_ms") or 0.0
            unknowns = len(trace.get("unknown_objects", []))
            line3 = self.font_small.render(
                f"unknowns in working memory: {unknowns}   "
                f"decision={float(budget_ms):.2f}ms / "
                f"{trace.get('budget', {}).get('limit_ms', 'n/a')}ms   "
                f"episodes={len(self.scenario.memory.episodes)}   "
                f"finish={self.scenario.finished_reason or 'running'}",
                True,
                COL_HUD_DIM,
            )
            hud.blit(line3, (12, 92))

        s.blit(hud, (0, hud_top))

    def _render(self) -> None:
        self.surface.fill(COL_BG)
        self._draw_scene(self.current_record)
        self._draw_canvas_hud(self.current_record)
        data = pygame.image.tostring(self.surface, "RGBA")
        image = QImage(
            data,
            self.surface.get_width(),
            self.surface.get_height(),
            QImage.Format.Format_RGBA8888,
        )
        self.canvas.setPixmap(QPixmap.fromImage(image))

    # ------------------------------------------------------------------
    # Side HUD
    # ------------------------------------------------------------------
    def _update_hud(self, record: CorridorStepRecord | None) -> None:
        if record is None:
            self.lbl_frame.setText("Frame: —")
            self.lbl_light.setText("Signal: —")
            self.lbl_ego.setText("Ego: —")
            self.lbl_lead.setText("Lead: —")
            self.lbl_action.setText("Selected: —")
            self.lbl_reason.setText("Reason: —")
            self.lbl_cost.setText("Cost: —")
            self.lbl_mode.setText("Mode: —")
            self.lbl_unknown.setText("Unknowns: —")
            self.lbl_budget.setText("Budget: —")
            self.txt_perception.setPlainText(
                "Press Play or Step to begin ANYA's corridor loop."
            )
            self.txt_candidates.setPlainText("")
            return

        trace = record.trace
        selected = record.selected_record
        mode = trace.get("final_mode", trace.get("mode", ""))
        self.lbl_frame.setText(
            f"Frame: {record.frame_id}   Tick: {record.tick}   "
            f"World step: {record.world_step_before}   "
            f"Time: {record.world_time_before:.1f}s"
        )
        signals = self._signal_objects(record)
        signal_summary = self._signal_summary(record)
        ego_signal_states = [
            self._signal_state(obj)
            for _role, obj in signals
            if self._signal_control(obj) != "cross"
        ]
        self.lbl_light.setText(f"Signals: {signal_summary}")
        if "red" in ego_signal_states:
            self.lbl_light.setStyleSheet(
                "color: #ff7070; font-weight: bold;"
            )
        elif "green" in ego_signal_states:
            self.lbl_light.setStyleSheet(
                "color: #70f07a; font-weight: bold;"
            )
        else:
            self.lbl_light.setStyleSheet("color: #aab;")
        self.lbl_ego.setText(
            f"Ego: ({record.ego_before[0]:.2f}, {record.ego_before[1]:.2f})m "
            f"-> ({record.ego_after[0]:.2f}, {record.ego_after[1]:.2f})m   "
            f"speed={record.ego_speed_after:.1f}m/s"
        )
        others: list[str] = []
        for role in sorted(record.roles_before):
            if role == "ego":
                continue
            before = record.roles_before[role]
            after = record.roles_after.get(role, before)
            others.append(
                f"{role}: ({before[0]:.2f},{before[1]:.2f})"
                f"->({after[0]:.2f},{after[1]:.2f})"
            )
        self.lbl_lead.setText(
            "Others: " + (" | ".join(others) if others else "none")
        )
        self.lbl_mode.setText(f"Mode: {mode}")
        if selected is not None:
            self.lbl_action.setText(f"Selected: {selected.get('action_id')}")
            self.lbl_action.setStyleSheet("color: #8ff59a; font-weight: bold;")
            self.lbl_cost.setText(
                f"Cost: {float(selected.get('cost', 0.0)):.4f}   "
                f"Violation: {float(selected.get('total_violation', 0.0)):.4f}"
            )
        else:
            self.lbl_action.setText("Selected: FAIL-SAFE")
            self.lbl_action.setStyleSheet("color: #ff7a7a; font-weight: bold;")
            self.lbl_cost.setText("Cost: —")
        self.lbl_reason.setText(
            f"Reason: {trace.get('reason', '') or 'lowest cost among feasible candidates'}"
            + (
                f"   Finish: {self.scenario.finished_reason}"
                if self.scenario.finished_reason
                else ""
            )
        )

        unknowns = trace.get("unknown_objects", [])
        clusters = len(self.scenario.memory.bucket.clusters)
        samples = sum(
            len(cluster.sample_ids)
            for cluster in self.scenario.memory.bucket.clusters
        )
        self.lbl_unknown.setText(
            f"Unknowns: {', '.join(unknowns) if unknowns else 'none'}   "
            f"Bucket: {clusters} cluster(s), {samples} sample(s)"
        )
        budget = trace.get("budget", {})
        elapsed = float(budget.get("elapsed_ms", 0.0) or 0.0)
        self.lbl_budget.setText(
            f"Budget: {elapsed:.2f}ms / {budget.get('limit_ms')}ms   "
            f"exhausted={trace.get('budget_exhausted')}   "
            f"episodes={len(self.scenario.memory.episodes)}"
        )

        perception_lines = ["ObjectBook classification (before tracking):"]
        for entry in record.classification:
            marker = "!" if entry["state"] != "KNOWN" else " "
            perception_lines.append(
                f"{marker} {entry['object_id']} <- {entry['raw_id']:<12} "
                f"{entry['class_name']:<7} {entry['status']:<8} "
                f"{entry['confidence']:.2f}"
            )
        if unknowns:
            perception_lines.append("")
            perception_lines.append(
                f"Unknown trace ids: {', '.join(unknowns)}"
            )
            perception_lines.append(
                f"UnknownBucket clusters: {clusters}, samples: {samples}"
            )
        self.txt_perception.setPlainText("\n".join(perception_lines))

        candidate_lines = ["Candidates evaluated this step:"]
        candidate_lines.append("-" * 42)
        for candidate in trace.get("candidates", []):
            status = "FEASIBLE" if candidate.get("feasible") else "REJECTED"
            marker = (
                ">>> "
                if candidate.get("action_id") == trace.get("selected")
                else "    "
            )
            line = (
                f"{marker}{str(candidate.get('action_id')):<22} {status:<8} "
                f"cost={float(candidate.get('cost', 0.0)):.4f}"
            )
            if candidate.get("rejection_reason"):
                line += f"\n      rejected: {candidate.get('rejection_reason')}"
            candidate_lines.append(line)
        if trace.get("fail_safe"):
            candidate_lines.append("")
            candidate_lines.append(
                f"Fail-safe: {trace['fail_safe'].get('message', '')}"
            )

        # Show runtime induction trace, if any.
        induction = trace.get("induction", {})
        if induction.get("enabled") and induction.get("records"):
            candidate_lines.append("")
            candidate_lines.append("─ Induction ─" + "─" * 30)
            for rec in induction["records"]:
                candidate_lines.append(
                    f"  {rec['name']}  "
                    f"layer={rec['layer_index']}  "
                    f"status={rec['status']}  "
                    f"has_rule={rec['has_rule']}"
                )

        # Show concept chain trace for intersection scenarios.
        for candidate in trace.get("candidates", []):
            rej = candidate.get("rejection_reason", "")
            if "concept" in rej.lower() and "YIELD" in rej:
                candidate_lines.append("")
                candidate_lines.append("─ Concept chain ─" + "─" * 28)
                parts = rej.split(";")
                for p in parts:
                    if "concept" in p.lower():
                        candidate_lines.append(f"  {p.strip()}")
                break

        self.txt_candidates.setPlainText("\n".join(candidate_lines))


def _obj_position(obj: Any) -> tuple[float, float] | None:
    if obj is None or obj.space is None:
        return None
    pos = obj.space.get("position")
    if pos is None:
        return None
    return float(pos[0]), float(pos[1])


def selected_schema_is(record: CorridorStepRecord | None, schema: str) -> bool:
    return record is not None and record.selected_schema == schema


def _lead_prediction(record: CorridorStepRecord | None) -> dict[str, Any]:
    if record is None or record.selected_record is None:
        return {}
    projection = record.selected_record.get("projection") or []
    for step in projection:
        predictions = step.get("agent_predictions") or {}
        lead_pred = predictions.get("agent_lead")
        if lead_pred:
            return lead_pred
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualise an ANYA corridor pipeline scenario."
    )
    parser.add_argument(
        "--scenario",
        choices=SCENARIO_NAMES,
        default="baseline",
        help="scenario preset to show on launch (default: baseline)",
    )
    args, qt_args = parser.parse_known_args()
    app = QApplication([sys.argv[0], *qt_args])
    window = CorridorVisualizer(scenario=args.scenario)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

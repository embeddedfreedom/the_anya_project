#!/usr/bin/env python3
# Copyright (C) 2026 Diptopal Basu (embeddedfreedom)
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
"""
ANYA AV Visualizer — PySide6 + PyGame

Shows ANYA driving an autonomous vehicle in slow motion with a heads-up
display of her thoughts (candidates, costs, violations, selected action,
reasoning).

No core files are touched — this is purely a domain-layer visualization tool.
"""

import sys
from pathlib import Path

import pygame
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QSlider, QCheckBox, QGroupBox, QTextEdit,
)

# ---- ANYA core imports ----
from domains.av import PROFILE, make_world
from domains.av.actions import apply_candidate
from core.engine import ThoughtEngine, EngineConfig
from core.memory import MemorySystem
from trace.log import candidate_action


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CELL_SIZE = 60          # pixels per meter (world is metric, not grid)
FPS = 30
STEP_DELAY_MS = 600     # ms between ANYA's decisions (slow animation)
WORLD_SIZE_M = 40.0     # half-width of the world in meters (40m x 40m view)

# Colours (3D-styled palette, matches chess/maze visualisers)
COL_ROAD       = (60, 60, 70)
COL_ROAD_SHADE = (40, 40, 45)
COL_LANE_LINE  = (200, 200, 200)
COL_COLLISION  = (255, 60, 60)
COL_EGO        = (60, 120, 255)
COL_EGO_SHAD   = (30, 60, 120)
COL_VEHICLE    = (120, 120, 120)
COL_VEHICLE_SHAD = (60, 60, 60)
COL_PEDESTRIAN = (255, 140, 0)
COL_PED_SHAD   = (150, 80, 0)
COL_TRAFFIC_LIGHT_RED   = (255, 60, 60)
COL_TRAFFIC_LIGHT_YELLOW = (255, 200, 0)
COL_TRAFFIC_LIGHT_GREEN  = (60, 255, 60)
COL_PATH       = (255, 220, 120)
COL_PATH_DIM   = (200, 170, 90)
COL_HUD_BG     = (20, 20, 30, 220)
COL_HUD_TEXT   = (240, 240, 255)
COL_HUD_GOOD   = (120, 255, 120)
COL_HUD_BAD    = (255, 120, 120)
COL_HUD_WARN   = (255, 220, 100)


class AVVisualizer(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ANYA — Autonomous Vehicle Visualizer")
        self.resize(1400, 900)

        # ---- Load world ----
        self.world = make_world()
        self.ego_id = self.world.context.get("ego_id", "ego")
        self.world_w = int(WORLD_SIZE_M * 2 * CELL_SIZE)
        self.world_h = int(WORLD_SIZE_M * 2 * CELL_SIZE)
        self.origin_x = self.world_w // 2   # pixel coord of world (0,0)
        self.origin_y = self.world_h // 2

        # ---- ANYA engine ----
        self.memory = MemorySystem()
        self.engine = ThoughtEngine(
            PROFILE, self.memory,
            EngineConfig(horizon=2, max_projections=1000),
        )
        self.step = 0
        self.path = []          # list of (x, y) ego positions for trail
        self.finished = False
        self.current_trace = None
        self.selected_candidate = None

        # ---- UI layout ----
        central = QWidget()
        self.setCentralWidget(central)
        main = QHBoxLayout(central)

        # Left: pygame canvas
        self.canvas = QLabel()
        self.canvas.setFixedSize(self.world_w + 40, self.world_h + 160)
        self.canvas.setStyleSheet("background-color: #101018; border: 2px solid #333;")
        main.addWidget(self.canvas, stretch=2)

        # Right: controls + HUD
        right = QVBoxLayout()
        main.addLayout(right, stretch=1)

        # Controls
        ctrl = QGroupBox("Controls")
        ctrl_layout = QVBoxLayout(ctrl)
        self.btn_step = QPushButton("Step Once")
        self.btn_step.setMaximumWidth(150)
        self.btn_step.clicked.connect(self._step_once)
        self.btn_play = QPushButton("Play / Pause")
        self.btn_play.setMaximumWidth(150)
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_reset = QPushButton("Reset")
        self.btn_reset.setMaximumWidth(150)
        self.btn_reset.clicked.connect(self._reset)
        self.chk_slow = QCheckBox("Slow motion")
        self.chk_slow.setMaximumWidth(150)
        self.chk_slow.setChecked(True)
        self.slider_speed = QSlider(Qt.Horizontal)
        self.slider_speed.setRange(50, 2000)
        self.slider_speed.setValue(STEP_DELAY_MS)
        self.slider_speed.valueChanged.connect(self._set_speed)
        ctrl_layout.addWidget(self.btn_step)
        ctrl_layout.addWidget(self.btn_play)
        ctrl_layout.addWidget(self.btn_reset)
        ctrl_layout.addWidget(self.chk_slow)
        ctrl_layout.addWidget(QLabel("Step delay (ms):"))
        ctrl_layout.addWidget(self.slider_speed)
        right.addWidget(ctrl)

        # HUD / thoughts
        hud = QGroupBox("ANYA's Thoughts (HUD)")
        hud_layout = QVBoxLayout(hud)
        self.lbl_pos = QLabel("Position: —")
        self.lbl_speed = QLabel("Speed: —")
        self.lbl_action = QLabel("Selected: —")
        self.lbl_reason = QLabel("Reason: —")
        self.lbl_cost = QLabel("Cost: —")
        self.lbl_viol = QLabel("Violation: —")
        self.lbl_step = QLabel("Step: 0")
        self.txt_candidates = QTextEdit()
        self.txt_candidates.setReadOnly(True)
        self.txt_candidates.setMaximumHeight(200)
        self.txt_candidates.setStyleSheet(
            "QTextEdit { background: #1a1a2e; color: #e0e0ff; font-family: monospace; font-size: 12px; }"
        )
        for w in (self.lbl_pos, self.lbl_speed, self.lbl_action, self.lbl_reason,
                  self.lbl_cost, self.lbl_viol, self.lbl_step, self.txt_candidates):
            hud_layout.addWidget(w)
        right.addWidget(hud)

        # Status
        self.lbl_status = QLabel("Ready — press Play or Step")
        self.lbl_status.setStyleSheet("color: #aaa; font-style: italic;")
        right.addWidget(self.lbl_status)
        right.addStretch()

        # ---- PyGame surface (off-screen rendering) ----
        pygame.init()
        self.surface = pygame.Surface((self.world_w + 40, self.world_h + 160))
        self.font = pygame.font.SysFont("monospace", 16)
        self.font_big = pygame.font.SysFont("monospace", 24, bold=True)
        self.font_small = pygame.font.SysFont("monospace", 12)

        # ---- Timer for animation ----
        self.timer = QTimer()
        self.timer.timeout.connect(self._tick)
        self._playing = False

        # Initial render
        self._render()
        self._update_hud(None)

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------
    def _world_to_pixel(self, pos: tuple[float, float]) -> tuple[int, int]:
        """Convert world (x, y) in meters to pixel coordinates."""
        px = int(self.origin_x + pos[0] * CELL_SIZE)
        py = int(self.origin_y - pos[1] * CELL_SIZE)  # y up in world, y down in pixels
        return px, py

    def _meter_to_pixel(self, m: float) -> int:
        return int(m * CELL_SIZE)

    # ------------------------------------------------------------------
    # Control handlers
    # ------------------------------------------------------------------
    def _set_speed(self, value: int) -> None:
        if self._playing:
            self.timer.stop()
            self.timer.start(value)

    def _toggle_play(self) -> None:
        if self.finished:
            self._reset()
            return
        self._playing = not self._playing
        if self._playing:
            delay = self.slider_speed.value() if self.chk_slow.isChecked() else 50
            self.timer.start(delay)
            self.lbl_status.setText("Playing…")
        else:
            self.timer.stop()
            self.lbl_status.setText("Paused")

    def _step_once(self) -> None:
        if self.finished:
            return
        self._tick()

    def _reset(self) -> None:
        self.timer.stop()
        self._playing = False
        self.finished = False
        self.step = 0
        self.world = make_world()
        self.memory = MemorySystem()
        self.engine = ThoughtEngine(
            PROFILE, self.memory,
            EngineConfig(horizon=2, max_projections=1000),
        )
        self.path = []
        self.current_trace = None
        self.selected_candidate = None
        self.btn_play.setText("Play / Pause")
        self.lbl_status.setText("Reset — press Play or Step")
        self._render()
        self._update_hud(None)

    # ------------------------------------------------------------------
    # Simulation tick
    # ------------------------------------------------------------------
    def _tick(self) -> None:
        if self.finished:
            self.timer.stop()
            return

        trace = self.engine.decide(self.world, PROFILE, trace_id=f"viz_{self.step}")
        sel_id = trace.get("selected")

        if sel_id is None:
            self.finished = True
            self.timer.stop()
            self.lbl_status.setText(
                f"FAIL-SAFE: {trace['fail_safe'].get('message', 'no feasible action')}"
            )
            self._render()
            self._update_hud(trace)
            return

        sel = next(c for c in trace["candidates"] if c.get("action_id") == sel_id)
        self.current_trace = trace
        self.selected_candidate = sel

        # Apply to real world
        apply_candidate(self.world, candidate_action(sel))

        # Record ego position for path trail
        ego = self.world.objects.get(self.ego_id)
        if ego is not None and ego.space is not None:
            self.path.append(tuple(ego.space["position"]))
        self.step += 1

        ctx = self.world.context or {}
        mode = ctx.get("mode", "normal")
        ego_vel = (0.0, 0.0)
        if ego is not None and ego.kinematics is not None:
            ego_vel = ego.kinematics.get("velocity", (0.0, 0.0))
        speed = (ego_vel[0] ** 2 + ego_vel[1] ** 2) ** 0.5
        self.lbl_status.setText(
            f"Selected: {sel['action_id']}  mode={mode}  "
            f"speed={speed:.1f}m/s  cost={sel.get('cost', 0):.4f}  "
            f"viol={sel.get('total_violation', 0):.4f}"
        )
        self._render()
        self._update_hud(trace)

    # ------------------------------------------------------------------
    # Rendering (PyGame off-screen -> QImage -> QLabel)
    # ------------------------------------------------------------------
    def _render(self) -> None:
        s = self.surface
        s.fill((10, 10, 16))

        # Draw road surface
        road_rect = pygame.Rect(0, 0, self.world_w, self.world_h)
        pygame.draw.rect(s, COL_ROAD, road_rect)

        # Draw lane markings (dashed center line)
        dash_len = self._meter_to_pixel(2.0)
        gap_len = self._meter_to_pixel(2.0)
        total = dash_len + gap_len
        num_dashes = self.world_h // total + 1
        for i in range(num_dashes):
            y = i * total
            pygame.draw.line(s, COL_LANE_LINE,
                             (self.origin_x, y),
                             (self.origin_x, min(y + dash_len, self.world_h)),
                             3)

        # Draw collision margin circles around ego (visual reference)
        ego = self.world.objects.get(self.ego_id)
        if ego is not None and ego.space is not None:
            ex, ey = self._world_to_pixel(ego.space["position"])
            margin_px = self._meter_to_pixel(2.0)  # COLLISION_MARGIN
            glow = pygame.Surface((margin_px * 2, margin_px * 2), pygame.SRCALPHA)
            pygame.draw.circle(glow, (255, 60, 60, 30), (margin_px, margin_px), margin_px)
            s.blit(glow, (ex - margin_px, ey - margin_px))

        # Draw path trail (dimmed)
        for pos in self.path[:-1]:
            px, py = self._world_to_pixel(pos)
            pygame.draw.rect(s, COL_PATH_DIM,
                             (px - 3, py - 3, 6, 6))

        # Draw all objects
        for oid, obj in self.world.objects.items():
            pos = obj.space.get("position") if obj.space else None
            if pos is None:
                continue
            px, py = self._world_to_pixel(pos)

            if obj.class_name == "vehicle":
                is_ego = (oid == self.ego_id)
                body_col = COL_EGO if is_ego else COL_VEHICLE
                shad_col = COL_EGO_SHAD if is_ego else COL_VEHICLE_SHAD
                # shadow
                pygame.draw.rect(s, shad_col, (px - 14 + 4, py - 8 + 4, 28, 16), border_radius=4)
                # body
                pygame.draw.rect(s, body_col, (px - 14, py - 8, 28, 16), border_radius=4)
                # roof
                pygame.draw.rect(s, (200, 200, 200), (px - 10, py - 10, 20, 6), border_radius=3)
                # direction arrow (velocity)
                if obj.kinematics is not None:
                    vx, vy = obj.kinematics.get("velocity", (0.0, 0.0))
                    speed = (vx ** 2 + vy ** 2) ** 0.5
                    if speed > 0.5:
                        arrow_len = min(self._meter_to_pixel(speed * 0.3), 40)
                        end_x = px + int(vx / speed * arrow_len)
                        end_y = py - int(vy / speed * arrow_len)
                        pygame.draw.line(s, (255, 255, 255), (px, py), (end_x, end_y), 3)
                        # arrowhead
                        pygame.draw.circle(s, (255, 255, 255), (end_x, end_y), 4)
                # label
                label = self.font_small.render(oid, True, (255, 255, 255))
                s.blit(label, (px - label.get_width() // 2, py + 12))

            elif obj.class_name == "pedestrian":
                # shadow
                pygame.draw.circle(s, COL_PED_SHAD, (px + 3, py + 3), 10)
                # body
                pygame.draw.circle(s, COL_PEDESTRIAN, (px, py), 10)
                # head
                pygame.draw.circle(s, (240, 200, 160), (px, py - 8), 6)
                # label
                label = self.font_small.render(oid, True, (255, 255, 255))
                s.blit(label, (px - label.get_width() // 2, py + 14))

            elif obj.class_name == "traffic_light":
                state = obj.domain_state.get("state", "red")
                if state == "red":
                    light_col = COL_TRAFFIC_LIGHT_RED
                elif state == "yellow":
                    light_col = COL_TRAFFIC_LIGHT_YELLOW
                else:
                    light_col = COL_TRAFFIC_LIGHT_GREEN
                # pole
                pygame.draw.line(s, (100, 100, 100), (px, py), (px, py + 30), 4)
                # light
                pygame.draw.circle(s, light_col, (px, py - 15), 10)
                # glow
                glow = pygame.Surface((40, 40), pygame.SRCALPHA)
                pygame.draw.circle(glow, (*light_col, 60), (20, 20), 15)
                s.blit(glow, (px - 20, py - 30))
                # label
                label = self.font_small.render(f"{oid} ({state})", True, (255, 255, 255))
                s.blit(label, (px - label.get_width() // 2, py + 12))

        # HUD overlay on the canvas surface
        hud = pygame.Surface((self.world_w + 40, 120), pygame.SRCALPHA)
        hud.fill(COL_HUD_BG)
        pygame.draw.rect(hud, (80, 80, 100), (0, 0, self.world_w + 40, 120), 2)

        title = self.font_big.render("ANYA — Spaciotemporal Autonomous Vehicle Reasoning", True, COL_HUD_TEXT)
        hud.blit(title, (10, 6))

        ctx = self.world.context or {}
        mode = ctx.get("mode", "normal")
        ego_vel = (0.0, 0.0)
        if ego is not None and ego.kinematics is not None:
            ego_vel = ego.kinematics.get("velocity", (0.0, 0.0))
        speed = (ego_vel[0] ** 2 + ego_vel[1] ** 2) ** 0.5
        pos = ego.space["position"] if ego is not None and ego.space is not None else (0.0, 0.0)
        pos_txt = self.font.render(f"Position: ({pos[0]:.1f}, {pos[1]:.1f})m   Speed: {speed:.1f}m/s   Mode: {mode}", True, COL_HUD_TEXT)
        hud.blit(pos_txt, (10, 34))

        step_txt = self.font.render(f"Step: {self.step}", True, COL_HUD_TEXT)
        hud.blit(step_txt, (400, 34))

        if self.selected_candidate is not None:
            sel = self.selected_candidate
            act_txt = self.font.render(f"Selected: {sel['action_id']}", True, COL_HUD_GOOD)
            hud.blit(act_txt, (10, 56))
            cost_txt = self.font.render(f"Cost: {sel.get('cost', 0):.4f}   Violation: {sel.get('total_violation', 0):.4f}", True, COL_HUD_TEXT)
            hud.blit(cost_txt, (250, 56))
            proj_txt = self.font.render(f"Projection confidence: {sel.get('projection_confidence', 0):.2f}", True, COL_HUD_TEXT)
            hud.blit(proj_txt, (500, 56))
        else:
            idle = self.font.render("Waiting to start…", True, (150, 150, 160))
            hud.blit(idle, (10, 56))

        s.blit(hud, (0, self.world_h + 20))

        # Convert to QImage and show
        data = pygame.image.tostring(s, "RGBA")
        img = QImage(data, s.get_width(), s.get_height(), QImage.Format_RGBA8888)
        pix = QPixmap.fromImage(img)
        self.canvas.setPixmap(pix)

    # ------------------------------------------------------------------
    # HUD text panel (PySide6 side panel)
    # ------------------------------------------------------------------
    def _update_hud(self, trace) -> None:
        ego = self.world.objects.get(self.ego_id)
        ego_vel = (0.0, 0.0)
        if ego is not None and ego.kinematics is not None:
            ego_vel = ego.kinematics.get("velocity", (0.0, 0.0))
        speed = (ego_vel[0] ** 2 + ego_vel[1] ** 2) ** 0.5
        pos = ego.space["position"] if ego is not None and ego.space is not None else (0.0, 0.0)
        ctx = self.world.context or {}
        mode = ctx.get("mode", "normal")

        self.lbl_pos.setText(f"Position: ({pos[0]:.1f}, {pos[1]:.1f})m   Mode: {mode}")
        self.lbl_speed.setText(f"Speed: {speed:.1f} m/s")
        self.lbl_step.setText(f"Step: {self.step}")

        if trace is None:
            self.lbl_action.setText("Selected: —")
            self.lbl_reason.setText("Reason: —")
            self.lbl_cost.setText("Cost: —")
            self.lbl_viol.setText("Violation: —")
            self.txt_candidates.setPlainText("Press Play or Step to begin ANYA's driving.")
            return

        sel = self.selected_candidate
        if sel is not None:
            self.lbl_action.setText(f"Selected: {sel['action_id']}")
            self.lbl_cost.setText(f"Cost: {sel.get('cost', 0):.4f}")
            self.lbl_viol.setText(f"Violation: {sel.get('total_violation', 0):.4f}")
        else:
            self.lbl_action.setText("Selected: FAIL-SAFE")
            self.lbl_cost.setText("Cost: —")
            self.lbl_viol.setText("Violation: —")

        reason = trace.get("reason", "")
        self.lbl_reason.setText(f"Reason: {reason}")

        # Candidate list
        lines = []
        lines.append("Candidates evaluated this step:")
        lines.append("-" * 44)
        for c in trace.get("candidates", []):
            status = "FEASIBLE" if c.get("feasible") else "REJECTED"
            marker = ">>> " if c.get("action_id") == trace.get("selected") else "    "
            rej = f"  [rejected: {c.get('rejection_reason')}]" if c.get("rejection_reason") else ""
            lines.append(
                f"{marker}{c.get('action_id'):<14} {status:<10} "
                f"cost={c.get('cost', 0):.4f} viol={c.get('total_violation', 0):.4f}{rej}"
            )
        if trace.get("fail_safe"):
            fs = trace["fail_safe"]
            lines.append("")
            lines.append(f"Fail-safe: {fs.get('message', '')}")
        self.txt_candidates.setPlainText("\n".join(lines))


def main() -> None:
    app = QApplication(sys.argv)
    win = AVVisualizer()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
